"""callfmt と、それを使う guided / copy の確かめ (モデルなし)。

偽のエンジンが「テンプレートが描く正解の呼び出し」の文字を 1 つずつ返す。ランタイムが書いた文字とモデル役が書いた文字を
つないだものが、テンプレートが同じ呼び出しを描いた文字と 1 文字も違わないこと、取り出した呼び出しが正しいことを見る。
  python3 bench/tests/test_callfmt.py TEMPLATE_FILE [...]   (.jinja か、chat_template を持つ tokenizer_config.json)
"""
import json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "variants"))
sys.path.insert(0, os.path.join(HERE, ".."))
import callfmt, bfcl
import guided, spancopy, choice

FUNCS = [{"name": "FNAME", "description": "first", "parameters": {"type": "dict", "required": ["KEYA"], "properties": {
            "KEYA": {"type": "integer"}, "KEYB": {"type": "string"}, "KEYC": {"type": "string", "enum": ["red", "blue"]}}}},
         {"name": "GNAME", "description": "second", "parameters": {"type": "dict", "required": [], "properties": {}}}]
CALLS = [("FNAME", {"KEYA": 5, "KEYB": "hello world"}), ("GNAME", {})]
QUESTION = [{"role": "user", "content": "Set KEYA to 5 and say hello world, then run GNAME"}]
TOK = re.compile(r"<[^<>\s]+>|\n|[ ]?[A-Za-z_]+|[ ]?\d+|[ ]?[^\sA-Za-z_\d]")  # タグは 1 トークン、改行も 1 トークン (Qwen の語彙に近い)


class Fake:
    url = "fake"

    def __init__(self, template, calls):
        self.t = callfmt._env().from_string(template)
        self.tools = bfcl.to_openai_tools(FUNCS)
        gp = self.render(QUESTION, gen=True)
        m = {"role": "assistant", "content": "", "tool_calls": [{"id": "q7x9z" + {"FNAME": "1111", "GNAME": "2222"}[n], "type": "function", "function": {"name": n, "arguments": a}} for n, a in calls]}
        full = self.render(QUESTION + [m])
        self.target = full[len(gp):] if full.startswith(gp) else None
        self.p = gp

    def render(self, msgs, gen=False):
        return self.t.render(messages=msgs, tools=self.tools, add_generation_prompt=gen, bos_token="<s>", eos_token="</s>", enable_thinking=False)

    def apply_template(self, messages, tools=None):
        return self.p

    def post(self, path, body):  # 1 文字 = 1 トークンの偽の語彙
        if path == "/tokenize":
            return {"tokens": [ord(c) for c in body["content"]]}
        if path == "/detokenize":
            return {"content": "".join(map(chr, body["tokens"]))}
        raise KeyError(path)

    def complete(self, prompt, n_predict=256, grammar=None, **kw):
        sofar = prompt[len(self.p):]
        assert self.target.startswith(sofar), "runtime wrote %r, template has %r" % (sofar[-60:], self.target[len(sofar) - 60:len(sofar) + 20])
        rest = self.target[len(sofar):]
        if grammar is None:
            toks = TOK.findall(rest)[:n_predict]
            out = "".join(toks)
        elif n_predict == 1:
            out = rest[:1]
        else:
            root = grammar.split("\n")[0][len("root ::= "):]
            lits = re.findall(r'"((?:[^"\\]|\\.)*)"', root)
            if re.fullmatch(r'\s*"(?:[^"\\]|\\.)*"(\s*\|\s*"(?:[^"\\]|\\.)*")*\s*', root):
                alts = [json.loads('"' + x + '"') for x in lits]
                out = max((a for a in alts if rest.startswith(a)), key=len)
            else:
                F = self.F
                ends = [F.sep_term, F.close_terms[-1]]
                out = next(rest[:L] for L in range(1, len(rest) + 1) if any(rest[:L].endswith(e) for e in ends))
        return {"content": out, "timings": {"prompt_n": 0, "predicted_n": 0, "prompt_ms": 0.0, "predicted_ms": 0.0}}


def check(path):
    tm = open(path).read()
    if path.endswith(".json"):
        tm = json.loads(tm)["chat_template"]
    F = callfmt.derive(tm, "<s>", "</s>")
    calls = CALLS[:1] if (F.single or F.join is None) else CALLS
    res = []
    for V in (guided.Variant, spancopy.Variant, choice.Variant):
        try:
            e = Fake(tm, calls)
        except Exception as ex:  # 道具を想定しない枠など、試験の見本を描けない
            res.append("%s: skipped (template error: %s)" % (V.name, str(ex)[:60]))
            continue
        if e.target is None or F.fallback:
            res.append("%s: skipped (template cannot render tool calls; fallback format)" % V.name)
            continue
        e.F = F
        v = V(e)
        v._fmt = F
        q = {"id": "t", "question": [QUESTION], "function": FUNCS}
        try:
            r = v.bfcl(q)
        except Exception as ex:
            res.append("%s: ERROR %s: %s" % (V.name, type(ex).__name__, str(ex)[:120]))
            continue
        want = [{n: a} for n, a in calls]
        ok = r["calls"] == want
        res.append("%s: %s %s" % (V.name, "ok" if ok else "WRONG", "" if ok else r["calls"]))
    return F, res


if __name__ == "__main__":
    bad = 0
    for p in sys.argv[1:]:
        try:
            F, res = check(p)
        except Exception as ex:
            print("==", os.path.basename(p), "ERROR in derive/check:", type(ex).__name__, str(ex)[:120])
            bad += 1
            continue
        print("==", os.path.basename(p), json.dumps(F.describe(), ensure_ascii=False))
        for line in res:
            print("  ", line)
            bad += "WRONG" in line or "ERROR" in line
    sys.exit(1 if bad else 0)
