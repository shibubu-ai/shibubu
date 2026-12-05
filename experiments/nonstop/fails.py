"""採点で落ちた確かめを 1 件ずつ出す (失敗の分けのため)。用事の文面と軌跡が入るので、出力はリポジトリに置かない。
  python3 fails.py <実験名> <用事 id...> > /root/w/fails_<名>.md
"""
import os, re, sys
from appworld.evaluator import evaluate_task
from appworld.task import Task
from appworld.common.path_store import path_store

exp, ids = sys.argv[1], sys.argv[2:]
for tid in ids:
    ev = evaluate_task(tid, exp, save_report=False)
    print("\n# %s  %d/%d  %s" % (tid, ev.pass_count, ev.num_tests, Task.load(tid).instruction))
    for f in ev.failures:
        print("- FAIL:", f["requirement"].replace("\n", " "))
        print("  ", f["trace"].split("----------")[-1].strip()[:600].replace("\n", "\n   "))
    md = os.path.join(path_store.experiment_outputs, exp, "tasks", tid, "logs", "environment_io.md")
    if os.path.exists(md):
        blocks = re.findall(r"```python\n(.*?)\n```", open(md).read(), flags=re.S)
        print("  code blocks: %d; last 3:" % len(blocks))
        for b in blocks[-3:]:
            print("   ```\n   " + b[:800].replace("\n", "\n   ") + "\n   ```")
