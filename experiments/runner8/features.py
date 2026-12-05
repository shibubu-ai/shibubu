"""runner 8: 落ちた件の型分けの手がかりを機械的に出す。用事の中身 (確かめの文、コード) が入るので、出力はリポジトリに置かない。
  python -I features.py <state_dir> <appworld の実験名> > ~/w/feat_<腕>.md
数える物: 確かめの通過、止まった理由、書き込みの API (auth/token と complete_task を除く post/put/patch/delete) の回数、
complete_task に渡した答え、お手本が答えを要るか、page_index を持つ一覧の API で 0 ページ目しか読まなかった物、
同じコードが 3 回以上続いた回数、文脈の最大。
"""
import json, os, re, sys
from appworld.evaluator import evaluate_task
from appworld.task import Task
from appworld.common.path_store import path_store

state, exp = sys.argv[1], sys.argv[2]
tdir = os.path.join(state, "tasks")
for tid in sorted(os.listdir(tdir)):
    rp = os.path.join(tdir, tid, "result.json")
    if not os.path.exists(rp):
        continue
    r = json.load(open(rp))
    logs = os.path.join(path_store.experiment_outputs, exp, "tasks", tid, "logs")
    calls = [json.loads(l) for l in open(os.path.join(logs, "api_calls.jsonl")) if l.strip()]
    writes = [c for c in calls if c["method"] in ("post", "put", "patch", "delete")
              and not c["url"].endswith("/auth/token") and "complete_task" not in c["url"]]
    comp = [c for c in calls if "complete_task" in c["url"]]
    pages = {}
    for c in calls:
        if c["method"] == "get" and "page_index" in c.get("data", {}):
            pages.setdefault(c["url"], set()).add(c["data"]["page_index"])
    task = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
    gt_answer = task.ground_truth.answer
    blocks = re.findall(r"```python\n(.*?)\n```", open(os.path.join(logs, "environment_io.md")).read(), flags=re.S)
    run, maxrun = 1, 1
    for a, b in zip(blocks, blocks[1:]):
        run = run + 1 if a.strip() == b.strip() else 1
        maxrun = max(maxrun, run)
    print("\n# %s  finished=%s tests=%s stop=%s steps=%d ctx=%d" % (tid, r["finished"], r["tests_passed"], r["stop"], r["steps"], r.get("max_ctx_used", 0)))
    print("instruction:", task.instruction)
    print("gt_answer:", repr(gt_answer)[:200], "| given:", [c["data"].get("answer") for c in comp])
    print("writes: %d %s" % (len(writes), sorted({c["url"] for c in writes})[:8]))
    print("gt api calls:", task.ground_truth.metadata.get("num_api_calls"), "| our api calls:", len(calls))
    print("page-index lists read only page 0:", [u for u, s in pages.items() if s == {0}])
    print("max same-code run:", maxrun, "| text_only:", r.get("text_only"), "| gated:", r.get("gated", 0))
    if not r["finished"]:
        ev = evaluate_task(tid, exp, save_report=False)
        for f in ev.failures:
            print("- FAIL:", f["requirement"].replace("\n", " ")[:300])
            print("   ", f["trace"].split("----------")[-1].strip()[:400].replace("\n", " "))
    for b in blocks[-2:]:
        print("   ```\n   " + b[:700].replace("\n", "\n   ") + "\n   ```")
