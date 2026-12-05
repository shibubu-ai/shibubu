"""E13 段 3 の集計 (id と数だけ)。  python3 summarize3.py <aw-out/e13> <stage2.csv> <出力 csv>"""
import csv, json, math, sys, collections
d, s2, out = sys.argv[1:4]
IDS = "6bdbc26_1 6bdbc26_2 6bdbc26_3 396c5a2_1 396c5a2_2 396c5a2_3 23cf851_1 23cf851_2 23cf851_3 383cbac_1 383cbac_2 383cbac_3".split()
def wilson(k, n, z=1.96):
    p = k / n; den = 1 + z * z / n; c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return round(100 * (c - h)), round(100 * (c + h))
rows = {}
for r in csv.DictReader(open(s2)):
    rows[(r["arm"], r["id"])] = dict(tests=r["tests_passed"], stop=r["stop"], steps=int(r["steps"]), read=int(r["read_tokens"]), wr=int(r["written_tokens"]))
for arm in ("pager_h23_isa2", "pager_h23_isa3"):
    for l in open("%s/%s.jsonl" % (d, arm)):
        r = json.loads(l)
        if "id" in r: rows[(arm, r["id"])] = dict(tests=r["tests_passed"], stop=r["stop"], steps=r["steps"], read=r["read_tokens"], wr=r["written_tokens"])
w = csv.writer(open(out, "w", newline="")); w.writerow("id,arm,tests_passed,all_passed,stop,steps,read_tokens,written_tokens".split(","))
for arm in ("pager_h23_pyfix", "pager_h23_isa", "pager_h23_isa2", "pager_h23_isa3"):
    k = n = 0
    for t in IDS:
        r = rows.get((arm, t))
        if not r: continue
        a, b = r["tests"].split("/"); ok = int(a) == int(b) and int(b) > 0
        w.writerow([t, arm, r["tests"], int(ok), r["stop"], r["steps"], r["read"], r["wr"]]); k += ok; n += 1
    print(arm, "通過 %d/%d" % (k, n), "95%% 幅 %d〜%d%%" % wilson(k, n), "止まり", dict(collections.Counter(rows[(arm, t)]["stop"] for t in IDS if (arm, t) in rows)))
for arm in ("pager_h23_isa2", "pager_h23_isa3"):
    L = [json.loads(l) for l in open("%s/%s.e13log.jsonl" % (d, arm))]
    print(arm, "返事", len(L), "一発目の変換失敗", sum(x["first_fail"] for x in L), "直らず", sum(x["final_fail"] for x in L), dict(collections.Counter(x["kind"] for x in L if x["first_fail"])))
