"""W2 + W6a: guided (W1) の上に、選ぶところも「決まったら残りは言語が書く」を足したもの。

  - W2 値は書かずに依頼文の範囲を指す: 文字列の値は、依頼文の単語の並び (最大 12 語) を候補にする。
    モデルには候補が分かれる所だけ 1 トークンずつ選ばせ、候補が 1 つに決まった所から先は、まるごとのトークンを言語が書き足す。
    依頼文にない文字列 (要約や作文) のために、モデルに聞くたびに「候補を外れて自由に書く」道を残す (計測 6 の J3、runtime の Copier と同じ)
  - W6a 道具・enum の値・任意の引数の鍵も同じやり方で選ぶ。名前の最初の 1〜2 トークンで分かれれば、残りはモデルに計算させない
  - 数字も、依頼文に書いてある数字を候補にする (外れる道も残す)
真偽値、配列や辞書は guided と同じく、型の文法で縛って生成させる。
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.dirname(__file__))
from guided import Variant as Guided, _lit, _val, _valf, _sp, _match, RULES
import bfcl  # noqa: F401  (guided と同じ道具の形に直すため)


def spans(text, max_words=80, max_len=12):
    """依頼文の、連続した単語の並び。文字列の値の候補になる。"""
    out = set()
    w = text.split()[:max_words]
    for i in range(len(w)):
        for j in range(i + 1, min(len(w), i + max_len) + 1):
            t = re.sub(r"[,:;?!.'\")]+$", "", re.sub(r"^['\"(]+", "", " ".join(w[i:j])))
            for x in {" ".join(w[i:j]), t, re.sub(r"'s$", "", t)}:  # 所有の 's は名前の一部ではない
                if x and '"' not in x and "\\" not in x and "\n" not in x:
                    out.add(x)
    return sorted(out)


_WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                     "sixteen seventeen eighteen nineteen twenty".split())}
_WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
               "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "half": 0.5, "dozen": 12})


def _num(v):
    return str(int(v)) if v == int(v) and abs(v) < 1e15 else repr(v)


def numbers(text, loose=False):
    """依頼文の数。loose (W2b): 書き方が違うだけの数も拾う ("300K"、"1,000"、"five"、"5%" → 5 と 0.05)。数の型だけで決まる変換に限る。"""
    out = set(re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", text))
    if loose:
        vals = set()
        for m in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text):
            try:
                vals.add(float(m.replace(",", "")))
            except ValueError:
                pass
        for w in re.findall(r"[a-z]+", text.lower()):
            if w in _WORDS:
                vals.add(float(_WORDS[w]))
        for m in re.findall(r"(-?\d+(?:\.\d+)?)\s*(?:%|percent)", text):
            vals.add(float(m) / 100)
        out |= {_num(v) for v in vals}
    return sorted(out)


class Variant(Guided):
    name = "copy"
    layer = "言語 (呼び出しの層) + OS (依頼文から写す)"
    stage = "W2 + W6a"
    about = "guided の上に、文字列の値は依頼文の範囲から選ばせ、候補が 1 つに決まった所から先は言語が書き足す。道具名・enum・鍵も同じ (W2 + W6a)"

    no_free = False  # True: 文字列は依頼文の範囲からしか選べない (W17)
    loose_nums = False  # True: 書き方が違うだけの数も候補にする (W2b)

    def __init__(self, engine):
        super().__init__(engine)
        self._tok, self._detok = {}, {}

    def toks(self, text):
        if text not in self._tok:
            self._tok[text] = self.e.post("/tokenize", {"content": text})["tokens"]
        return self._tok[text]

    def detok(self, ts):
        k = tuple(ts)
        if k not in self._detok:
            self._detok[k] = self.e.post("/detokenize", {"tokens": list(ts)})["content"]
        return self._detok[k]

    def _force(self, cur, rem):
        """残りの候補すべてで同じになる、まるごとのトークンの部分 (トークンの境目を壊さない)。"""
        if len(rem) == 1:
            ts = self.toks(rem[0][len(cur):])
            return self.detok(ts) if ts else ""
        if any(c == cur for c in rem) or not os.path.commonprefix([c[len(cur):] for c in rem]):
            return ""
        ts = [self.toks(c[len(cur):]) for c in rem]
        common = []
        for col in zip(*ts):
            if all(x == col[0] for x in col):
                common.append(col[0])
            else:
                break
        text = self.detok(common) if common else ""
        return text if text and all(c.startswith(cur + text) for c in rem) else ""

    def choose(self, prompt, cands, acc, free=None):
        """cands から 1 つ選ばせて、その文字列を返す。free は「候補を外れて自由に書く」ときの文法 (なければ候補だけ)。"""
        cur = ""
        while True:
            rem = [c for c in cands if c.startswith(cur)]
            if not rem:
                if free is None:
                    raise RuntimeError("no candidate for %r" % cur)
                return cur + self._go(prompt + cur, "root ::= " + free(cur) + "\n" + RULES, 128, acc)
            if len(rem) == 1 and rem[0] == cur:
                return cur
            f = self._force(cur, rem)
            if f:
                acc["forced_chars"] = acc.get("forced_chars", 0) + len(f)
                cur += f
                if free is None or not (len(rem) == 1 and rem[0] == cur):
                    continue
                return cur  # 1 つに決まって最後まで書き足した
            alts = [(_lit(c[len(cur):]) if c != cur else '""') for c in rem]
            if free is not None:
                alts.append(free(cur))
            t = self._go(prompt + cur, "root ::= " + " | ".join("(" + a + ")" for a in alts) + "\n" + RULES, 1, acc)
            if not t:
                if cur in rem:
                    return cur
                raise RuntimeError("empty token")
            cur += t
            if cur in cands and not any(c != cur and c.startswith(cur) for c in cands):
                return cur

    def _one(self, p, out, fns, tools, acc):
        F = self.fmt
        if len(fns) == 1:
            name = fns[0]["name"]
        else:
            name = self.choose(p + out, [f["name"] for f in fns], acc)  # W6a
        fn = next(f for f in fns if f["name"] == name)
        ps = next(t["function"]["parameters"] for t in tools if t["function"]["name"] == name).get("properties", {})
        req = [k for k in fn["parameters"].get("required", []) if k in ps]
        opt = [k for k in ps if k not in req]
        out += name + F.a_head
        lead = F.a_rest
        args = {}
        text = " ".join(m["content"] for m in self._q["question"][0] if m["role"] == "user")
        src = spans(text)
        nums = numbers(text, self.loose_nums)
        quote = '"' if F.style == "json" else ""
        sbody = r'( [^"\\\n] | "\\" ["\\/bfnrtu] )* "\"" ' if F.style == "json" else "rawstr "

        def value(k):
            nonlocal out, lead
            out += lead + F.key(k, ps[k])
            terms = [F.sep_term] if req else (F.close_terms if not opt else [F.sep_term] + F.close_terms)
            tg = "(" + " | ".join(_lit(t) for t in terms) + ")"
            pk = ps[k]
            ksp = F.sp(pk)
            if isinstance(pk.get("enum"), list) and pk["enum"]:
                v = self.choose(p + out, [ksp + F.enc(x) + t for x in pk["enum"] for t in terms], acc)
            elif pk.get("type", "string") == "string":
                pre = ksp + quote

                def free(cur):
                    head = pre[len(cur):] if len(cur) < len(pre) else ""
                    return (_lit(head) + " " if head else "") + sbody + tg
                v = self.choose(p + out, [ksp + F.enc(s) + t for s in src for t in terms], acc, None if self.no_free else free)  # W2
            elif pk.get("type") in ("integer", "number", "float") and nums:
                # 数字も依頼文に書いてあれば写す (BFCL の数字の引数の 70〜85% は依頼文にそのまま出てくる)
                isint = pk.get("type") == "integer"
                cands = [ksp + n + t for n in nums if not (isint and "." in n) for t in terms]

                def free(cur):
                    if len(cur) < len(ksp):
                        return _lit(ksp[len(cur):]) + " " + _val(pk) + " " + tg
                    if cur == ksp:
                        return _val(pk) + " " + tg
                    return ('[0-9]* ' if isint else '[0-9]* ("." [0-9]+)? ') + tg
                v = self.choose(p + out, cands, acc, free) if cands else self._go(p + out, "root ::= " + _sp(F, pk) + _val(pk) + " " + tg + "\n" + RULES, 128, acc)
            else:
                v = self._go(p + out, "root ::= " + _sp(F, pk) + _valf(pk, F) + " " + F.term_g(terms) + "\n" + RULES, 128, acc)
            more, body = F.split(v)
            args[k] = F.parse(body, pk)
            out += ksp + body
            lead = F.sep
            return more

        more = True
        while req:
            more = value(req.pop(0))
        while opt:
            if not args:
                alts = {None: F.empty_rest[:1], **{k: F.a_rest + F.key(k, ps[k]) for k in opt}}
                k = _match(self.choose(p + out, list(alts.values()), acc), alts)
                if k is None:
                    break
            elif not more:
                break
            elif len(opt) == 1:
                k = opt[0]
            else:
                alts = {k: F.sep_rest + F.key(k, ps[k]) for k in opt}
                k = _match(self.choose(p + out + F.sep_term, list(alts.values()), acc), alts)
            opt.remove(k)
            more = value(k)
        out += F.close if args else F.empty_rest
        return out, name, args

    def bfcl(self, q):
        self._q = q
        r = super().bfcl(q)
        r.setdefault("forced_chars", 0)
        return r
