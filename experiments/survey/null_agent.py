"""何もしない腕（較正用）: 依頼を読まずにすぐ complete_task を呼ぶ。答えの要る用事には何も返さない。
採点を通る数と、確かめの通過数を出す。「確かめの通過率」を物差しにするときの床（何もしなくても通る分）を測る。

  cd <AppWorld の data のある場所> && python <repo>/experiments/survey/null_agent.py --ids a_1,b_2 --out null.json
出すもの: 用事ごとの success、確かめの数、通った数（文面は出さない）。
"""
import argparse
import json

from appworld import AppWorld, load_task_ids

ap = argparse.ArgumentParser()
ap.add_argument("--ids", default="")
ap.add_argument("--split", default="")
ap.add_argument("--out", required=True)
a = ap.parse_args()
ids = [i for i in a.ids.split(",") if i]
for s in [x for x in a.split.split(",") if x]:
    ids += load_task_ids(s)
res = {}
for tid in ids:
    with AppWorld(task_id=tid, experiment_name="survey_null") as w:
        w.execute("apis.supervisor.complete_task()")
        d = w.evaluate().to_dict()
    res[tid] = {"success": bool(d["success"]), "num_tests": d["num_tests"], "passes": len(d["passes"])}
json.dump(res, open(a.out, "w"), indent=1)
n = len(res)
print("用事 %d、採点を通った %d、確かめ %d 中 %d 通過" % (n, sum(v["success"] for v in res.values()),
      sum(v["num_tests"] for v in res.values()), sum(v["passes"] for v in res.values())))
