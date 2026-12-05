"""*_seam の腕 (L13): 道具の名前の継ぎ目がトークンの中に来るとき、継ぎ目の頭まで戻って名前と一緒に書かせるか。モデルは回さない。
  python3 bench/tests/test_seam.py
"""
import os, sys
H = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(H, "variants"), H]
import guided
from variants import load  # noqa: E402  (bench/ を sys.path に入れる)


class Eng:
    """Qwen3.5 の語彙をまねる: "=" と名前の頭が 1 トークン ("=list")。"""
    def __init__(self, merge=True):
        self.merge, self.calls = merge, []

    def post(self, path, body):
        s = body["content"]
        i = s.rfind("=")
        if self.merge and i >= 0:
            return {"tokens": [{"id": 1, "piece": s[:i]}, {"id": 2, "piece": s[i:i + 5]}, {"id": 3, "piece": s[i + 5:]}]}
        return {"tokens": [{"id": 1, "piece": s[:i + 1]}, {"id": 2, "piece": s[i + 1:]}]}  # Qwen3 の形: 境目で切れる

    def complete(self, prompt, n_predict=256, grammar=None, **kw):
        self.calls.append((prompt, grammar))
        name = grammar.split('"')[1]  # 最初の候補を選ぶ
        return {"content": name, "timings": {"prompt_n": 1, "predicted_n": 1, "prompt_ms": 0, "predicted_ms": 0}}


def acc():
    return dict(prompt_tok=0, gen_tok=0, prompt_ms=0, gen_ms=0, turns=0)


fns = [{"name": "list_files"}, {"name": "move"}]
out = "<tool_call>\n<function="
fail = 0
for mod in ("guided_seam", "copy_seam", "numcopy_seam", "choice_seam"):
    e = Eng()
    v = load(mod)(e)
    name = v.choose_name("P", out, fns, acc())
    p, g = e.calls[-1]
    ok = name == "list_files" and p == "P<tool_call>\n<function" and '"=list_files"' in g and '"=move"' in g
    fail += not ok
    print(("ok  " if ok else "FAIL"), mod, repr(name), repr(p[-12:]))
# 既定の腕は替えない、継ぎ目が境目に来る語彙では戻らない
for mod, merge in (("guided", True), ("guided_seam", False)):
    e = Eng(merge)
    name = load(mod)(e).choose_name("P", out, fns, acc())
    p, g = e.calls[-1]
    ok = name == "list_files" and p == "P" + out and '"list_files"' in g
    fail += not ok
    print(("ok  " if ok else "FAIL"), mod, "merge" if merge else "no-merge", repr(name))
assert guided.seam(Eng(), out, ["move"]) == len(out) - 1

# *_seam2: 値の後の区切りをトークンの境目まで延ばす (Qwen3.5 の語彙: "<" "parameter" "=" は別々のトークン)
import callfmt


class Tok:
    def post(self, path, body):
        import re
        parts = re.findall(r"</|<|parameter|function|tool_call|>|=|\n|[^<>=\n]+", body["content"])
        return {"tokens": [{"id": i, "piece": x} for i, x in enumerate(parts)]}


F = callfmt.Fmt(open="<tool_call>\n<function=", a=">\n<parameter=", kv=">\n", sep="\n</parameter>\n<parameter=",
                close="\n</parameter>\n</function>\n</tool_call>", empty=">\n</function>\n</tool_call>",
                join="\n<tool_call>\n<function=", style="raw")
H = guided.heal_terms(Tok(), F)
ok = (F.sep_term, H.sep_term, H.sep_rest, H.close_terms) == ("\n</parameter>\n<p", "\n</parameter>\n<parameter", "=", ["\n</parameter>\n</"])
ok = ok and H.split("blue\n</parameter>\n<parameter") == (True, "blue") and H.split("blue\n</parameter>\n</") == (False, "blue")
fail += not ok
print(("ok  " if ok else "FAIL"), "heal_terms", repr(H.sep_term), H.close_terms)
assert fail == 0, f"{fail} seam checks failed"
if __name__ == "__main__":
    sys.exit(0)
