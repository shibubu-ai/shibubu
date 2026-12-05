"""I10 の使い道（spec 2 の頼み、2026-12-01）: 種だけ変えた 4 本から 1 本選ぶ決め方を比べる。決め方は回す前に固定した。
  (i)   門（select_by_gates の 4 つ）で外れの一番少ない本のうち、種の小さい本（今の決め方）
  (ii)  門で外れの一番少ない本のうち、申告の行の対数確率の最小が一番高い本（申告のない本は一番低い扱い）
  (iii) 答えと書き込みの列が一致する本の多数決（同数なら種の小さい本）
  cd ~/aw && python /home/user/murasaki/experiments/inv10/select4.py --seeds 1,2,3,4 --out /home/user/murasaki/experiments/inv10/results/select4_easy12b.json
数字と id だけを出す。
"""
import argparse, json, os, sys
from collections import Counter
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "approach"))
from select_by_gates import gates, load_raw
from appworld.evaluator import evaluate_task

IDS = "29caf6f_1 29caf6f_2 29caf6f_3 ccb4494_1 ccb4494_2 ccb4494_3 07b42fd_1 07b42fd_2 07b42fd_3 302c169_2 76f2c72_3 302c169_1".split()
ap = argparse.ArgumentParser()
ap.add_argument("--seeds", default="1,2,3,4")
ap.add_argument("--prefix", default="inv10b_s")
ap.add_argument("--out", required=True)
a = ap.parse_args()
seeds = [int(s) for s in a.seeds.split(",")]
claims = {}
for s in seeds:
    p = "runs/%s%d.claims.jsonl" % (a.prefix, s)
    for l in open(p) if os.path.exists(p) else []:
        r = json.loads(l)
        st = r["steps"][-1] if r["steps"] else {}
        claims[(r["id"], s)] = st.get("claim_lp_min") if r["called_complete"] else None
rows, tot = {}, Counter()
for tid in IDS:
    arms = {}
    for s in seeds:
        e = a.prefix + str(s)
        raw = load_raw(os.path.join("experiments", "outputs", e, "tasks", tid, "logs", "api_calls.jsonl"))
        if raw is None:
            continue
        g = gates(tid, raw)
        writes = [(r["method"].lower(), r["url"], {k: v for k, v in (r.get("data") or {}).items() if k != "access_token"})
                  for r in raw if r["method"].lower() != "get" and not r["url"].startswith("/api_docs") and "/auth/" not in r["url"]]
        comp = [w for w in writes if w[1] == "/supervisor/message"]
        sig = json.dumps([comp[-1][2].get("answer") if comp else None, [w for w in writes if w[1] != "/supervisor/message"]], sort_keys=True, default=str)
        arms[s] = dict(fails=sum(1 for v in g.values() if not v), passed=bool(evaluate_task(tid, e, save_report=False).success),
                       lp=claims.get((tid, s)), sig=sig)
    if len(arms) < len(seeds):
        print("missing", tid, sorted(arms)); continue
    best = min(v["fails"] for v in arms.values())
    top = [s for s in seeds if arms[s]["fails"] == best]
    pick_i = top[0]
    pick_ii = max(top, key=lambda s: (arms[s]["lp"] if arms[s]["lp"] is not None else -1e9, -s))
    cnt = Counter(arms[s]["sig"] for s in seeds)
    m = max(cnt.values())
    pick_iii = [s for s in seeds if cnt[arms[s]["sig"]] == m][0]
    rows[tid] = {"passed": {s: arms[s]["passed"] for s in seeds}, "fails": {s: arms[s]["fails"] for s in seeds},
                 "lp": {s: arms[s]["lp"] for s in seeds}, "pick": [pick_i, pick_ii, pick_iii]}
    tot["any"] += any(arms[s]["passed"] for s in seeds)
    for k, p in zip(("i", "ii", "iii"), (pick_i, pick_ii, pick_iii)):
        tot[k] += arms[p]["passed"]
    for s in seeds:
        tot["seed%d" % s] += arms[s]["passed"]
summ = dict(n=len(rows), **tot)
print(json.dumps(summ))
os.makedirs(os.path.dirname(a.out), exist_ok=True)
json.dump({"summary": summ, "rows": rows}, open(a.out, "w"), indent=1)
