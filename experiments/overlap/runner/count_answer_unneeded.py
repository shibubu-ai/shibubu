"""答え不要なのに complete_task に答えを付けた用事を数える (モデルなし、手元の記録だけ)。
使い方: cd ~/w/aw && ~/w/venv/bin/python count_answer_unneeded.py ~/w/runs/B z2
出力は数と id だけ。依頼文と答えの中身は出さない。"""
import glob, os, re, sys
from appworld.task import Task
d, arm = sys.argv[1], sys.argv[2]
tot, ret, ids_ret, ids_none = 0, 0, [], []
for f in sorted(glob.glob(os.path.join(d, arm + ".*.dump.jsonl"))):
    tid = os.path.basename(f)[len(arm) + 1:-len(".dump.jsonl")]
    if not os.path.exists(f.replace(".dump", "")) or not os.path.getsize(f.replace(".dump", "")):
        continue
    if Task.load(task_id=tid, ground_truth_mode="full").ground_truth.answer is not None:
        continue
    tot += 1
    calls = re.findall(r'complete_task\(([^)]*)\)', open(f).read())
    if calls and 'answer=' in calls[-1]:
        ret += 1; ids_ret.append(tid)
    else:
        ids_none.append(tid)
print("答え不要の用事 %d 件のうち、答えを付けて返した %d 件 %s、付けなかった %s" % (tot, ret, ids_ret, ids_none))
