"""run_synth.py の結果を集計する。正解数と 95% の幅 (Wilson)、差し込みまでの時間、計算し直したトークン。
  python3 score.py runs/*.jsonl [--by kind]"""
import collections, json, math, sys

def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (100 * (c - h), 100 * (c + h))

files = [x for x in sys.argv[1:] if not x.startswith("--")]
by_kind = "--by" in sys.argv
rows = [json.loads(l) for f in files for l in open(f)]
groups = collections.OrderedDict()
for r in rows:
    key = (r["id"].split("_")[0] if by_kind else "all", r["mode"])
    groups.setdefault(key, []).append(r)
print("| 種類 | やり方 | 正解 | 95% の幅 | 計算し直し | 前もって作る | 最初のトークンまで |")
print("|---|---|---|---|---|---|---|")
for (k, m), g in groups.items():
    n = len(g); ok = sum(x["ok"] for x in g); lo, hi = wilson(ok, n)
    mean = lambda f: sum(x[f] for x in g) / n
    print("| %s | `%s` | %d/%d (%.0f%%) | %.0f〜%.0f%% | %.0f / %.0f tok | %.0f ms | %.0f ms |" % (
        k, m, ok, n, 100 * ok / n, lo, hi, mean("recomputed"), mean("doc_tok"), mean("prep_ms"), mean("ttft_ms")))
