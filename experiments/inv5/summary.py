"""I5 の集計: 送り方ごとの、KV_B と同じ答えの割合、F1、送る量。"""
import json, sys, collections
sys.path.insert(0, "bench"); import tasks
rows = [json.loads(l) for l in open(sys.argv[1])]
agg = collections.defaultdict(lambda: [0, 0.0, 0.0])
for r in rows:
    for m, v in r["modes"].items():
        a = agg[m]; a[0] += v["same"]; a[1] += v["f1"]; a[2] += v["sent"]
n = len(rows)
print("n=%d  ref F1 %.3f" % (n, sum(r["ref_f1"] for r in rows) / n))
for m, (s, f1, sent) in agg.items():
    lo, hi = tasks.wilson(s, n)
    print("%-8s same %2d/%d (%.0f%%, 95%% %.0f-%.0f)  F1 %.3f  sent %.3f" % (m, s, n, 100 * s / n, 100 * lo, 100 * hi, f1 / n, sent / n))
