"""NOTICE-from-spec 20:25Z: 答え不要の用事のうち、complete_task に答えを付けて落ちた件数 (数と id だけ。依頼文と答えの中身は出さない)。
  cd ~/w/appworld && venv/bin/python3 <repo>/bench/r16_answer_count.py <experiment 名> <runs jsonl>
種類の読みは experiments/approach/select_by_gates.py の kind() (H23 の決めと同じ読み)。"""
import json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "experiments", "approach"))
from select_by_gates import kind
from appworld import AppWorld

exp, runs = sys.argv[1], sys.argv[2]
fin = {}
for l in open(runs):
    if l.strip():
        r = json.loads(l); fin[r["id"]] = bool(r.get("finished"))
noans, returned, fell = [], [], []
for tid in fin:
    p = "experiments/outputs/%s/tasks/%s/logs/api_calls.jsonl" % (exp, tid)
    raw = [json.loads(l) for l in open(p) if l.strip()] if os.path.exists(p) else []
    comp = [r for r in raw if r["url"] == "/supervisor/message"]
    with AppWorld(task_id=tid, experiment_name="r16_count", random_seed=100) as w:
        k = kind(w.task.instruction)
    if k != "action":
        continue
    noans.append(tid)
    ans = (comp[-1].get("data") or {}).get("answer") if comp else None
    if ans is not None and str(ans).strip() != "":
        returned.append(tid)
        if not fin[tid]:
            fell.append(tid)
print(json.dumps(dict(runs=len(fin), no_answer_needed=len(noans), returned_answer=returned, returned_and_failed=fell,
                      no_answer_ids=noans), ensure_ascii=False))
