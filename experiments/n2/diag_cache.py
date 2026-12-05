"""N2 の診断: 出力が分かれた原因が「保存・復元」か「最後の 1 トークンの読み直し (数値の差)」かを切り分ける。
各本で (A) 読み直し 2 回の一致 (決まり方の確認)、(B) 同じ席のまま cache_prompt で書かせた文 (保存・復元なし) と A の一致、
(C) 保存→消去→復元→書かせた文と A の一致、を数え、食い違った場合は一致した先頭のトークン数 (文字数) も出す。数だけ。"""
import argparse, os, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.argv, argv = sys.argv[:1], sys.argv[1:]
import importlib.util
spec = importlib.util.spec_from_file_location("ss", os.path.join(os.path.dirname(__file__), "slot_state.py"))
src = open(spec.origin).read().split("ap = argparse")[0]
ns = {}; exec(src, ns)
gen, slot, source_tokens, detok = ns["gen"], ns["slot"], ns["source_tokens"], ns["detok"]
ap = argparse.ArgumentParser(); ap.add_argument("--port", type=int, default=8120); ap.add_argument("--save-dir", required=True)
ap.add_argument("--repo", required=True); ap.add_argument("--n", type=int, default=10); ap.add_argument("--tokens", type=int, default=2048)
a = ap.parse_args(argv)
toks = source_tokens(a.port, a.repo)
def common(x, y):
    n = 0
    for p, q in zip(x, y):
        if p != q: break
        n += 1
    return n
res = {"A": 0, "B": 0, "C": 0}
for i in range(a.n):
    lo = (i * 3001) % max(1, len(toks) - a.tokens)
    prompt = detok(a.port, toks[lo:lo + a.tokens]) + "\n# Continue the code:"
    slot(a.port, "erase", None); base, _, _ = gen(a.port, prompt, False)
    slot(a.port, "erase", None); base2, _, _ = gen(a.port, prompt, False)
    slot(a.port, "erase", None); gen(a.port, prompt, False)
    keep, _, tmk = gen(a.port, prompt, True)            # B: 保存・復元なしで、使い回しの 1 トークン読み直しだけ
    slot(a.port, "erase", None); gen(a.port, prompt, False)
    slot(a.port, "save", "diag.bin"); slot(a.port, "erase", None); slot(a.port, "restore", "diag.bin")
    got, _, _ = gen(a.port, prompt, True)               # C: 保存→復元
    res["A"] += base == base2; res["B"] += base == keep; res["C"] += base == got
    print(i, "A", base == base2, "B", base == keep, common(base, keep), "C", base == got, common(base, got), "reprocessed", tmk.get("prompt_n"), flush=True)
os.remove(os.path.join(a.save_dir, "diag.bin"))
print("A 読み直し同士 %d/%d、B 保存なしの使い回し %d/%d、C 保存→復元 %d/%d" % (res["A"], a.n, res["B"], a.n, res["C"], a.n))
