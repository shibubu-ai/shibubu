"""murasaki の呼び出しの層 (2 版目)。モデルが学習した JSON の形のまま、決まっている文字はランタイムが書く。

v0 の短い形式 (short) は、JSON の形を変えたことで 0.6B が崩れた (文字列の書き始めに JSON の切れ端を書いて暴走)。
「JSON の括弧やキー名をモデルが書く」手順は要らないが、形を変えて消すのではなく、モデルに書かせない形で消す。
  - プロンプトは基準 (plain) と同じ (chat テンプレートに tools を渡したもの)
  - 呼ぶかどうか: 基準と同じく、モデルの最初の 1 トークンが <tool_call> かどうか
  - どの道具か: 道具が 1 つなら選ぶところではないので、ランタイムが書く。複数なら名前の候補だけの文法で選ばせる
  - 引数: 鍵はランタイムが書き、値と、その後ろの区切り ("," = まだある、"}" = 終わり) をモデルに書かせる。値は型と enum の文法で縛る
  - 任意の引数を足すときは、どれを足すかを鍵の候補だけの文法で選ばせる (残りが 1 つならランタイムが書く)
  - 1 つ書き終えたら、続けて呼ぶかどうかもモデルに選ばせる (parallel: 1 往復に複数の呼び出し)
先行研究の jump-forward decoding (SGLang、XGrammar) の応用。
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import bfcl
import callfmt

STR = r'"\"" ( [^"\\\n] | "\\" ["\\/bfnrtu] )* "\""'
RULES = ("str ::= " + STR + "\nint ::= \"-\"? [0-9]+\nnum ::= \"-\"? [0-9]+ (\".\" [0-9]+)? ([eE] [-+]? [0-9]+)?\n"
         'json ::= str | num | "true" | "false" | "null" | "[" ( json ("," " "? json)* )? "]" | '
         '"{" ( str ":" " "? json ("," " "? str ":" " "? json)* )? "}"\n'
         'rawstr ::= [^\\n]*\n')


# 呼び出しの終わり。Qwen の語彙には "}}\n" が 1 トークンであり、学習した形ではここで閉じる。
# 最初の版は "}" "}"? だけを許していたので、モデルが一番書きたい "}}\n" が文法で弾かれ、次点の "," (任意の引数を足す) が選ばれていた
END = '("}" "}"? "\\n"?)'
ENDS = ["}", "}}", "}}\n"]


def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n") + '"'


def _val(p):
    """JSON の値 1 つの文法 (型と enum で縛る)。"""
    if isinstance(p.get("enum"), list) and p["enum"]:
        return "(" + " | ".join(_lit(json.dumps(x, ensure_ascii=False)) for x in p["enum"]) + ")"
    t = p.get("type", "string")
    if t == "string":
        return "str"
    if t == "integer":
        return "int"
    if t in ("number", "float"):
        return "num"
    if t == "boolean":
        return '("true" | "false")'
    if t in ("array", "tuple"):
        it = _val(p["items"]) if isinstance(p.get("items"), dict) else "json"
        return '("[" ( %s ("," " "? %s)* )? "]")' % (it, it)
    return "json"


def _valf(p, F):
    """値の文法を、テンプレートの値の書き方に合わせる (raw: Qwen3.5 の <parameter=..> のように引用符なし)。"""
    if F.style == "raw":
        if isinstance(p.get("enum"), list) and p["enum"]:
            return "(" + " | ".join(_lit(F.enc(x)) for x in p["enum"]) + ")"
        t = p.get("type", "string")
        if t == "string":
            return "rawstr"
        if t == "boolean":
            return '("True" | "False" | "true" | "false")'
    return _val(p)


def _sp(F, p=None):
    return _lit(F.sp(p)) + " " if F.sp(p) else ""


def _match(c, alts):
    """選ばれた文字が、どの候補か。"""
    for k, a in alts.items():
        if c == a:
            return k
    return next(k for k, a in alts.items() if c.strip() == a.strip())


def _starts(o, t):
    """モデルが書き始めた t が、呼び出しの始まり o と同じ道か。片方がもう片方の頭なら同じ。頭の 2 文字以上が同じでも同じとみる
    (Llama 3.2 は枠の '{"name": ' でなく '{"type": "function", ...' と書き始めることがある、P16 の 2026-12-01 の回し直し)。"""
    return bool(t) and (o.startswith(t) or t.startswith(o) or len(os.path.commonprefix([o, t])) >= 2)


def _tok_end(engine, text, pos):
    """text をモデルの語彙で切ったとき、文字の位置 pos 以上で最初のトークンの境目。部品が取れなければ pos のまま。"""
    try:
        toks = engine.post("/tokenize", {"content": text, "with_pieces": True})["tokens"]
    except Exception:
        return pos
    at = 0
    for t in toks:
        piece = t.get("piece") if isinstance(t, dict) else None
        if not isinstance(piece, str):
            return pos
        at += len(piece)
        if at >= pos:
            return at
    return pos


def heal_terms(engine, F):
    """値の後の区切り (次の鍵へ / 終わり) を、モデルに書かせる所の終わりがトークンの中に来ないよう延ばした Fmt の写し。
    Qwen3.5 の枠では区切りを "\n</parameter>\n<p" で止めていたので、モデルが書きたい "parameter" の 1 トークンが文法で弾かれ、
    "p" と "/" の比べになって "/" (閉じる) が勝ち、任意の引数を一度も足さなかった (0.8B の dev、2026-12-01。"p" の対数確率 -26 程度)。
    延ばした分は区切りの文字の中だけ (鍵の名前には入らない)。Qwen3 の形 (", \"" と "}") では境目が合っているので変わらない。"""
    import copy
    G = copy.copy(F)
    v = "5"  # 数の値 (どちらの書き方でも同じ文字)
    b = _tok_end(engine, v + F.sep + "KEYA", len(v) + len(F.sep_term)) - len(v)
    if len(F.sep_term) < b <= len(F.sep):
        G.sep_term, G.sep_rest = F.sep[:b], F.sep[b:]
    if len(F.close_terms) == 1:
        b = _tok_end(engine, v + F.close, len(v) + len(F.close_terms[0])) - len(v)
        if len(F.close_terms[0]) < b <= len(F.close):
            G.close_terms = [F.close[:b]]
    return G


def seam(engine, written, names):
    """言語が書いた文字 written の後ろに、モデルが names のどれかを続ける。その継ぎ目がモデルの語彙で 1 つのトークンの中に
    来ることがある (Qwen3.5 の枠: "<function=" の "=" と名前の頭で "=list" が 1 トークン)。そのまま続けさせると、モデルは
    学習で見ていないトークンの並びの後ろを書くことになる。継ぎ目をまたぐトークンの頭まで戻る位置を返す (lang/form.py の seam と同じ)。"""
    cut = len(written)
    for name in names:
        try:
            toks = engine.post("/tokenize", {"content": written + name, "with_pieces": True})["tokens"]
        except Exception:
            return len(written)
        pos = 0
        for t in toks:
            piece = t.get("piece") if isinstance(t, dict) else None
            if not isinstance(piece, str):  # 文字にならないトークン、または部品を返さないエンジン
                return len(written)
            if pos < len(written) < pos + len(piece):
                cut = min(cut, pos)
            pos += len(piece)
    return cut


class Variant:
    name = "guided"
    layer = "言語 (呼び出しの層)"
    stage = "W1"
    about = "JSON の形のまま、括弧・キー名・決まった道具名はランタイムが書き、モデルには選ぶところ (呼ぶか、道具、値、任意の引数) だけを書かせる"

    def __init__(self, engine):
        self.e = engine

    def _go(self, prompt, grammar, n, acc, fresh=False):
        # fresh: 1 往復目は、前の問題や別の試作が残した KV を使わず読み直す (基準と同じ条件で、読む時間も数える)
        r = self.e.complete(prompt, n_predict=n, grammar=grammar, stop=["<|im_end|>"], cache_prompt=not fresh)
        t = r["timings"]
        acc["prompt_tok"] += t["prompt_n"]; acc["gen_tok"] += t["predicted_n"]
        acc["prompt_ms"] += t["prompt_ms"]; acc["gen_ms"] += t["predicted_ms"]; acc["turns"] += 1
        return r["content"]

    @property
    def fmt(self):
        """呼び出しの形。モデルのファイルの chat テンプレートから作る (callfmt)。"""
        if getattr(self, "_fmt", None) is None:
            self._fmt = callfmt.from_engine(self.e)
            if self.heal_terms:
                self._fmt = heal_terms(self.e, self._fmt)
        return self._fmt

    late_call = False  # True: 1 トークン目が呼び出しでなくても、自由に書かせて呼び出しの始まりが出たらそこから続ける (*_late の腕)

    def _late(self, p, o, acc, n=256):
        """自由に n トークンまで書かせ、呼び出しの始まり o で止まったら、それまでの文を返す。呼ばなければ None。
        plain は「説明の文 → 呼び出し」と書くことがあるが、guided は 1 トークン目で呼ぶかを決めるので呼ばなかった (0.8B dev の 2 問)。"""
        r = self.e.complete(p, n_predict=n, stop=[o, "<|im_end|>"], cache_prompt=True)
        tm = r["timings"]
        acc["prompt_tok"] += tm["prompt_n"]; acc["gen_tok"] += tm["predicted_n"]
        acc["prompt_ms"] += tm["prompt_ms"]; acc["gen_ms"] += tm["predicted_ms"]; acc["turns"] += 1
        if r.get("stopping_word") == o:
            return r["content"]
        return None

    heal = False  # True: 道具の名前の継ぎ目をトークンの境目まで戻す (L13、*_seam の腕。既定は替えない)
    heal_terms = False  # True: 値の後の区切りもトークンの境目まで延ばす (*_seam2 の腕)

    def choose_name(self, p, out, fns, acc, at=None):
        """どの道具か (候補の名前だけの文法でモデルに書かせる)。W6b (toolken.py) はここだけを差し替える。"""
        cut = seam(self.e, out, [f["name"] for f in fns]) if self.heal else len(out)
        lead = out[cut:]  # 継ぎ目の手前の文字は、名前と一緒にモデルに書かせる (候補の文法の頭に入れる)
        g = "root ::= " + " | ".join(_lit(lead + f["name"]) for f in sorted(fns, key=lambda f: -len(f["name"])))
        return self._go(p + out[:cut], g, 48, acc)[len(lead):]

    def _one(self, p, out, fns, tools, acc):
        """呼び出し 1 つ分 (out は呼び出しの始まりまで書いてある)。鍵や括弧はランタイムが書き、選ぶところだけモデルに書かせる。"""
        F = self.fmt
        if len(fns) == 1:
            name = fns[0]["name"]
        else:
            name = self.choose_name(p, out, fns, acc, at=out)
        fn = next(f for f in fns if f["name"] == name)
        ps = next(t["function"]["parameters"] for t in tools if t["function"]["name"] == name).get("properties", {})
        req = [k for k in fn["parameters"].get("required", []) if k in ps]
        opt = [k for k in ps if k not in req]
        out += name + F.a_head
        lead = F.a_rest
        args = {}

        def value(k):
            nonlocal out, lead
            out += lead + F.key(k, ps[k])
            terms = [F.sep_term] if req else (F.close_terms if not opt else [F.sep_term] + F.close_terms)
            v = self._go(p + out, "root ::= " + _sp(F, ps[k]) + _valf(ps[k], F) + " " + F.term_g(terms) + "\n" + RULES, 128, acc)
            more, body = F.split(v)
            args[k] = F.parse(body, ps[k])
            out += F.sp(ps[k]) + body
            lead = F.sep
            return more

        more = True
        while req:
            more = value(req.pop(0))
        while opt:
            if not args:  # 必須の引数がない道具: 任意を足すかどうかから聞く
                alts = {None: F.empty_rest[:1], **{k: F.a_rest + F.key(k, ps[k]) for k in opt}}
                k = _match(self._go(p + out, "root ::= " + " | ".join(_lit(a) for a in alts.values()), 32, acc), alts)
                if k is None:
                    break
            elif not more:
                break
            elif len(opt) == 1:
                k = opt[0]
            else:
                alts = {k: F.sep_rest + F.key(k, ps[k]) for k in opt}
                k = _match(self._go(p + out + F.sep_term, "root ::= " + " | ".join(_lit(a) for a in alts.values()), 32, acc), alts)
            opt.remove(k)
            more = value(k)
        out += F.close if args else F.empty_rest
        return out, name, args

    def bfcl(self, q):
        t0 = time.time()
        acc = {"prompt_tok": 0, "gen_tok": 0, "prompt_ms": 0.0, "gen_ms": 0.0, "turns": 0}
        fns = q["function"]
        tools = bfcl.to_openai_tools(fns)
        p = self.e.apply_template(q["question"][0], tools=tools)
        F = self.fmt
        first = self._go(p, None, 1, acc, fresh=True)  # 呼ぶかどうかは基準と同じ 1 トークン目で決まる
        if not first.strip():
            # 文字に出ない特殊なトークン (Llama 3.2 の <|python_tag|> など) で始まったときは、もう少し書かせて見る
            first = self._go(p, None, 4, acc)
        o, t = F.open.lstrip(), first.strip()
        out = F.open
        if not _starts(o, t):
            prose = self._late(p, o, acc) if self.late_call else None
            if prose is None:
                return dict(acc, calls=[], ms=(time.time() - t0) * 1000, raw=first)
            # 説明の文を書いてから呼ぶ形: 文はモデルが書いたまま残し、その後ろから同じ手順で呼び出しを書かせる
            p += prose
            out = o if prose.endswith("\n") else F.open
        calls = []
        while True:
            out, name, args = self._one(p, out, fns, tools, acc)
            calls.append({name: args})
            if len(calls) >= 8 or F.join is None:
                break
            # 続けて呼ぶかどうかもモデルが選ぶ (Qwen3 の形では、次の呼び出しは "\n<tool_call>" で始まる)
            nxt = self._go(p + out, None, 2, acc)
            if not nxt.strip():  # 続きが改行から始まる枠 (GLM-4.6 の "\n\n<tool_call>") は、もう少し読む
                nxt = self._go(p + out, None, 6, acc)
            j, t = F.join.lstrip(), nxt.strip()
            if not _starts(j, t):  # 2 トークンが続きの名前まで読むこともある ("<tool_call>GNAME")
                break
            out += F.join
        out += F.final  # 呼び出しの並びを包む終わり (なければ空)
        r = dict(acc, calls=calls, ms=(time.time() - t0) * 1000, raw=out[:600])
        if F.fallback:
            r["fmt"] = "fallback"
        return r
