"""値の前と、任意の引数の鍵を選ぶ所の継ぎ目が、モデルの語彙でトークンの中に来るかを数える (モデルは回さない。/tokenize だけ)。

guided の書き方 (bench/variants/guided.py) で、言語が書いた文字の後ろにモデルが続ける所は 3 つある:
  name   道具の名前 ("<function=" の後)。L13 の seam で直した所 (比べのため数える)
  value  値 (鍵の後ろ F.key(k) の後)。ここで継ぎ目がトークンの中なら、値の頭と鍵の終わりが 1 トークンに混ざっている
  optkey 任意の引数の鍵 (値の後の区切り F.sep_term の後。seam2 では区切りを延ばしてある)
各所で「言語が書いた文字 + 正解の続き」を切り、境目をまたぐトークンがあるかを数える。正解の値は BFCL dev の answer の最初の候補 (dev なので見てよい)。
  BENCH_THREADS=1 python3 bench/count_seam_terms.py ~/w/models/Qwen3.5-0.8B-Q4_K_M.gguf [--port 8301]
"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "variants"))
import engine as E
import tasks
import callfmt
import guided


def straddles(e, text, pos):
    toks = e.post("/tokenize", {"content": text, "with_pieces": True})["tokens"]
    at = 0
    for t in toks:
        n = len(t["piece"])
        if at < pos < at + n:
            return t["piece"]
        at += n
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--port", type=int, default=8301)
    ap.add_argument("--out")
    a = ap.parse_args()
    e = E.Engine(a.model, port=a.port, ctx=2048)
    try:
        F0 = callfmt.from_engine(e)
        F2 = guided.heal_terms(e, F0)
        print("sep_term %r -> %r, close_terms %r -> %r" % (F0.sep_term, F2.sep_term, F0.close_terms, F2.close_terms))
        cnt = {}
        ex = {}
        def add(kind, sub, hit, sample):
            c = cnt.setdefault((kind, sub), [0, 0]); c[1] += 1
            if hit:
                c[0] += 1
                ex.setdefault((kind, hit), sample)
        for sub in tasks.BFCL.SUBSETS:
            for q in tasks.BFCL.load(sub, None, "dev"):
                fns = {f["name"]: f for f in q["function"]}
                for call in q.get("answer") or []:
                    name, args = next(iter(call.items()))
                    if name not in fns:
                        continue
                    out = F0.open + name + F0.a_head + F0.a_rest
                    ps = fns[name]["parameters"].get("properties", {})
                    req = [k for k in fns[name]["parameters"].get("required", []) if k in ps]
                    for i, (k, cands) in enumerate(args.items()):
                        if k not in ps or not cands or cands[0] in ("", None):
                            continue
                        v = cands[0]
                        is_opt = k not in req
                        if i > 0 and is_opt:
                            for tag, F in (("seam", F0), ("seam2", F2)):
                                w = out + F.sep_term
                                add("optkey_" + tag, sub, straddles(e, w + F.sep_rest + F.key(k, ps[k]), len(w)), (k,))
                        w = (out if i == 0 else out + F0.sep) + F0.key(k, ps[k])
                        add("value", sub, straddles(e, w + F0.sp(ps[k]) + F0.enc(v), len(w)), (k, F0.enc(v)[:20]))
                        out = w + F0.sp(ps[k]) + F0.enc(v)
        tot = {}
        for (kind, sub), (h, n) in sorted(cnt.items()):
            t = tot.setdefault(kind, [0, 0]); t[0] += h; t[1] += n
        for kind, (h, n) in sorted(tot.items()):
            print("%-14s %4d/%-4d (%.1f%%)" % (kind, h, n, 100.0 * h / max(n, 1)))
        print("examples:", json.dumps({"%s %r" % k: v for k, v in list(ex.items())[:20]}, ensure_ascii=False))
        if a.out:
            json.dump({"sep_term": [F0.sep_term, F2.sep_term], "by_subset": {"%s|%s" % k: v for k, v in cnt.items()},
                       "total": tot, "examples": {"%s %r" % k: v for k, v in ex.items()}}, open(a.out, "w"), ensure_ascii=False, indent=1)
    finally:
        e.stop()


if __name__ == "__main__":
    main()
