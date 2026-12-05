"""呼び出しの形を、モデルのファイルの chat テンプレートから作る (guided / copy をモデルに依らなくする)。

guided (W1) と copy (W2 + W6a) は、決まった文字 (括弧、鍵の前後、呼び出しの始まりと終わり) をランタイムが書く。
最初の版は Qwen3 の <tool_call>{"name": ..., "arguments": {...}}</tool_call> を決め打ちしていた。
ここでは、テンプレートに見本の呼び出しを通して描かせ、その文字の並びから区切りを切り出す
(llama.cpp の差分による自動の解析器 chat-diff-analyzer と同じ考え方)。

見本: 道具 FNAME に {KEYA: 5, KEYB: 7}、{KEYA: "VALS", ...}、{} を渡したもの、2 つ続けた呼び出し、普通の返事 ANSWERTEXT。
切り出すもの (Qwen3 の値):
  open   呼び出しの始まりから名前の前まで           '<tool_call>\\n{"name": "'
  a      名前の後から最初の鍵の前まで               '", "arguments": {"'
  kv     鍵の後から値の前まで                       '": '
  sep    値の後から次の鍵の前まで                   ', "'
  close  最後の値の後から呼び出しの終わりまで       '}}\\n</tool_call>'
  empty  引数なしのとき、名前の後から終わりまで     '", "arguments": {}}\\n</tool_call>'
  join   続けて呼ぶとき、終わりの後から次の名前まで '\\n<tool_call>\\n{"name": "' (続けて呼べない形なら None)
  style  文字列の値の書き方: "json" (引用符つき) か "raw" (Qwen3.5 の <parameter=..> のようにそのまま)
テンプレートが呼び出しを描けないとき (道具に対応しないモデル) は、JSON の形 {"name": .., "arguments": {..}} を使い、fallback=True にする。
"""
import datetime, json, os


def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


class Fmt:
    def __init__(self, open, a, kv, sep, close, empty, join, style, fallback=False, single=False, kv_str=None, final=""):
        self.open, self.a, self.kv, self.sep, self.close, self.empty = open, a, kv, sep, close, empty
        self.join, self.style, self.fallback, self.single = join, style, fallback, single
        # 文字列の値の前だけ鍵の後ろが違う枠 (DeepSeek-V4 の string="true") と、続けて呼ぶ並びを包む終わり (</tool_calls>)
        self.kv_str = kv if kv_str is None else kv_str
        self.final = final
        # 値の前の空白は、ランタイムが書かずに値の文法の頭に入れる (トークンの境目を学習した形に合わせる: ' "' は 1 トークン)
        self.kv_head = kv.rstrip(" ")
        self.kv_sp = kv[len(self.kv_head):]
        # 値の後: 「次の鍵へ」と「終わり」が分かれる最初の文字までをモデルに書かせる
        d = len(os.path.commonprefix([sep, close]))
        self.sep_term, self.sep_rest = sep[:d + 1], sep[d + 1:]
        nl = close.find("\n", d + 1)
        e = len(close) if nl < 0 else nl + 1
        self.close_terms = [close[:j] for j in range(d + 1, e + 1)]  # Qwen3: "}", "}}", "}}\n" (学習した形の "}}\n" は 1 トークン)
        if close[d + 1:e].strip("}]) \n"):
            # 分かれた後に文字 (タグの名前など) が続く形 (Qwen3.5 の "\n</parameter>\n</function>") は、分かれる所で止める。
            # 1 文字ずつ任意にすると、モデルが文字を飛ばして "</>" と書き、値に混ざった (Qwen3.5-0.8B、2026-12-01)
            self.close_terms = self.close_terms[:1]
        # 引数を足すか、足さずに閉じるか (必須の引数がない道具)
        da = len(os.path.commonprefix([a, empty]))
        self.a_head, self.a_rest, self.empty_rest = a[:da], a[da:], empty[da:]

    def enc(self, v):
        """値 1 つを、テンプレートが描く形の文字にする。"""
        if self.style == "raw" and isinstance(v, str):
            return v
        if self.style == "raw" and isinstance(v, bool):
            return str(v)
        return json.dumps(v, ensure_ascii=False)

    def _kv(self, p):
        return self.kv_str if (p or {}).get("type", "string") == "string" else self.kv

    def key(self, k, p=None):
        return k + self._kv(p).rstrip(" ")

    def sp(self, p=None):
        kv = self._kv(p)
        return kv[len(kv.rstrip(" ")):]

    def close_g(self):
        """終わりの文法: 分かれる文字の後は 1 文字ずつ任意 (Qwen3 では ("}" "}"? "\\n"?)、学習した "}}\\n" も通す)。"""
        d = len(self.close_terms[0])
        rest = self.close_terms[-1][d:]
        return "(" + _lit(self.close_terms[0]) + "".join(" " + _lit(c) + "?" for c in rest) + ")"

    def term_g(self, terms):
        alts = ([_lit(self.sep_term)] if self.sep_term in terms else []) + ([self.close_g()] if self.close_terms[0] in terms else [])
        return alts[0] if len(alts) == 1 else "(" + " | ".join(alts) + ")"

    def split(self, v):
        """モデルが書いた「値 + 区切り」を、(まだ続くか, 値の文字) に分ける。"""
        if self.style == "json":
            v = v.strip()
        if v.endswith(self.sep_term):
            return True, v[:-len(self.sep_term)]
        for t in sorted(self.close_terms, key=len, reverse=True):
            t = t.strip() if self.style == "json" else t
            if t and v.endswith(t):
                v = v[:-len(t)]
                break
        if self.style == "json":
            v += "}" * max(0, v.count("{") - v.count("}"))  # 値が辞書のとき、区切りと一緒に削った閉じ括弧を戻す
        return False, v

    def parse(self, body, p):
        if self.style == "raw":
            if isinstance(p.get("enum"), list):
                for x in p["enum"]:
                    if self.enc(x) == body:
                        return x
            t = p.get("type", "string")
            if t == "string":
                return body
            if t == "boolean":
                return body.strip().lower() == "true"
        try:
            return json.loads(body)
        except ValueError:
            return body

    def describe(self):
        return {k: getattr(self, k) for k in ("open", "a", "kv", "kv_str", "sep", "close", "empty", "join", "final", "style", "fallback")}


FALLBACK = dict(open='{"name": "', a='", "arguments": {"', kv='": ', sep=', "', close="}}", empty='", "arguments": {}}', join=None, style="json")


def _env():
    import jinja2
    from jinja2.ext import Extension

    class _Generation(Extension):
        """{% generation %}...{% endgeneration %} (学習用の印) は中身をそのまま描く。"""
        tags = {"generation"}

        def parse(self, parser):
            next(parser.stream)
            return parser.parse_statements(["name:endgeneration"], drop_needle=True)

    env = jinja2.Environment(extensions=["jinja2.ext.loopcontrols", _Generation], trim_blocks=False, lstrip_blocks=False)

    def _raise(m):
        raise jinja2.exceptions.TemplateError(m)
    env.globals["raise_exception"] = _raise
    env.globals["strftime_now"] = lambda f: datetime.datetime.now().strftime(f)
    # transformers と同じ tojson (jinja2 の既定は < > & を \\u003c などに変える)
    env.filters["tojson"] = lambda x, indent=None, ensure_ascii=False, sort_keys=False, separators=None, **_: json.dumps(
        x, ensure_ascii=ensure_ascii, indent=indent, sort_keys=sort_keys, separators=tuple(separators) if separators else None)
    return env


def derive(template, bos="", eos=""):
    """chat テンプレートの文字から Fmt を作る。"""
    t = _env().from_string(template)
    tools = [{"type": "function", "function": {"name": n, "description": "d", "parameters": {"type": "object", "properties": {
        "KEYA": {"type": "integer"}, "KEYB": {"type": "integer"}}, "required": []}}} for n in ("FNAME", "GNAME")]
    user = {"role": "user", "content": "UQ"}

    def call(name, args):
        # id は Mistral などの枠が求める形 (英数字 9 文字)。名前と値に重ならない文字にする
        return {"id": "q7x9z" + {"FNAME": "1111", "GNAME": "2222"}[name], "type": "function", "function": {"name": name, "arguments": args}}

    def render(msgs, gen=False):
        return t.render(messages=msgs, tools=tools, add_generation_prompt=gen, bos_token=bos, eos_token=eos, enable_thinking=False)

    def seg(calls=None, content=""):
        m = {"role": "assistant", "content": content}
        if calls:
            m["tool_calls"] = calls
        full, gp = render([user, m]), render([user], gen=True)
        n = len(gp) if full.startswith(gp) else len(os.path.commonprefix([full, gp]))
        return full[n:]

    try:
        ans = seg(content="ANSWERTEXT")
        eot = ans[ans.find("ANSWERTEXT") + len("ANSWERTEXT"):]
        strip = lambda s: s[:-len(eot)] if eot and s.endswith(eot) else s.rstrip()
        A = strip(seg([call("FNAME", {"KEYA": 5, "KEYB": 7})]))
        C = strip(seg([call("FNAME", {"KEYA": "VALS", "KEYB": 7})]))
        E = strip(seg([call("FNAME", {})]))
    except Exception:
        return Fmt(**FALLBACK, fallback=True)
    iF = A.find("FNAME")
    if iF < 0:
        return Fmt(**FALLBACK, fallback=True)
    iKA = A.find("KEYA", iF); i5 = A.find("5", iKA + 4); iKB = A.find("KEYB", i5); i7 = A.find("7", iKB + 4)
    if min(iKA, i5, iKB, i7) < 0 or A[iKA + 4:i5] != A[iKB + 4:i7]:
        return Fmt(**FALLBACK, fallback=True)
    iV = C.find("VALS")
    style = "json" if iV > 0 and C[iV - 1] == '"' else "raw"
    iKC = C.find("KEYA", C.find("FNAME"))
    kv_str = C[iKC + 4:iV - (1 if style == "json" else 0)] if 0 < iKC < iV else None
    close = A[i7 + 1:]
    join, single, final = None, False, ""
    try:
        B = strip(seg([call("FNAME", {"KEYA": 5, "KEYB": 7}), call("GNAME", {"KEYA": 5, "KEYB": 7})]))
        iG = B.find("GNAME")
        if iG > 0 and B.startswith(A):
            join = B[len(A):iG]
        elif iG > 0:
            # 呼び出しの並びを包む形 (<tool_calls> ... </tool_calls>): 1 つの終わりと、包みの終わりを分ける
            cp = len(os.path.commonprefix([A, B]))
            if i7 + 1 < cp < iG and B[iG + 5:].startswith(A[iF + 5:iKA]):  # 2 つ目も同じ形のときだけ (Kimi は呼び出しの番号が名前の後に入る)
                close, final, join = A[i7 + 1:cp], A[cp:], B[cp:iG]
    except Exception:
        single = True  # Llama 3.2 のように、1 回に 1 つしか呼べないテンプレート
    empty = E[E.find("FNAME") + 5:]
    if final and empty.endswith(final):
        empty = empty[:-len(final)]  # 引数なしの呼び出しも、包みの終わりは最後に 1 回だけ
    return Fmt(open=A[:iF], a=A[iF + 5:iKA], kv=A[iKA + 4:i5], sep=A[i5 + 1:iKB], close=close,
               empty=empty, join=join, style=style, single=single, kv_str=kv_str, final=final)


def from_engine(engine):
    """動いている llama-server のテンプレート (モデルのファイルのもの) から作る。"""
    import urllib.request
    p = json.loads(urllib.request.urlopen(engine.url + "/props", timeout=60).read())
    return derive(p.get("chat_template") or "", p.get("bos_token") or "", p.get("eos_token") or "")
