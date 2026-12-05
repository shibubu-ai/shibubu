"""E13 段 2 の集計 (id と数だけ)。  python3 summarize.py <aw-out/e13 のパス> <出力 csv>"""
import csv, json, math, sys
d, out = sys.argv[1], sys.argv[2]
ARMS = [("pager_h23_pyfix", "A"), ("pager_h23_isa", "B")]
IDS = "6bdbc26_1 6bdbc26_2 6bdbc26_3 396c5a2_1 396c5a2_2 396c5a2_3 23cf851_1 23cf851_2 23cf851_3 383cbac_1 383cbac_2 383cbac_3".split()

def wilson(k, n, z=1.96):
    if not n: return (0, 0)
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den; h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (round(100 * (c - h)), round(100 * (c + h)))

rows = {}; 
for arm, _ in ARMS:
    for l in open("%s/%s.jsonl" % (d, arm)):
        r = json.loads(l); rows[(arm, r["id"])] = r
w = csv.writer(open(out, "w", newline=""))
w.writerow("id,arm,tests_passed,all_passed,stop,steps,api_calls,read_tokens,cached_tokens,written_tokens,seconds".split(","))
tot = {}
for arm, tag in ARMS:
    k = n = rt = wt = st = 0
    for t in IDS:
        r = rows.get((arm, t))
        if not r: continue
        a, b = r["tests_passed"].split("/"); ok = int(a) == int(b) and int(b) > 0
        w.writerow([t, arm, r["tests_passed"], int(ok), r["stop"], r["steps"], r["api_calls"], r["read_tokens"], r["cached_tokens"], r["written_tokens"], round(r["seconds"])])
        n += 1; k += ok; rt += r["read_tokens"]; wt += r["written_tokens"]; st += r["steps"]
    tot[tag] = (k, n, rt, wt, st)
    print(tag, arm, "通過 %d/%d" % (k, n), "95%% 幅 %d〜%d%%" % wilson(k, n), "往復 %d 読み %d 書き %d" % (st, rt, wt))
if all(tot[x][1] == 12 for x in tot):
    print("B/A 読み %.2f 書き %.2f 往復 %.2f" % (tot["B"][2] / tot["A"][2], tot["B"][3] / tot["A"][3], tot["B"][4] / tot["A"][4]))
both = [t for t in IDS if (ARMS[0][0], t) in rows and (ARMS[1][0], t) in rows]
print("両方そろった件", len(both))
# 同じ止まり方 (complete_task) で終わった両腕の件だけの比べ (上限や文脈あふれで往復が伸びた件を除く)
pair = [t for t in both if rows[(ARMS[0][0], t)]["stop"] == "complete_task" and rows[(ARMS[1][0], t)]["stop"] == "complete_task"]
f = lambda arm, key: sum(rows[(arm, t)][key] for t in pair)
print("両腕とも complete_task の件", pair)
print("読み B/A %.2f 書き B/A %.2f 往復 B/A %.2f 往復あたりの読み B/A %.2f 往復あたりの書き B/A %.2f" % (
    f(ARMS[1][0], "read_tokens") / f(ARMS[0][0], "read_tokens"), f(ARMS[1][0], "written_tokens") / f(ARMS[0][0], "written_tokens"),
    f(ARMS[1][0], "steps") / f(ARMS[0][0], "steps"),
    (f(ARMS[1][0], "read_tokens") / f(ARMS[1][0], "steps")) / (f(ARMS[0][0], "read_tokens") / f(ARMS[0][0], "steps")),
    (f(ARMS[1][0], "written_tokens") / f(ARMS[1][0], "steps")) / (f(ARMS[0][0], "written_tokens") / f(ARMS[0][0], "steps"))))
