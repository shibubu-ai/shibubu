"""pager_h23_seq の並びの元表を作る。train の用事のお手本の解だけから (dev、test は使わない)。
出すもの bench/variants/seq_table.json: 場面ごとの {用事の id、依頼文の hash (依頼文そのものは残さない)、アプリごとの API の初出の並び}。
  cd ~/aw && python3 -I /home/user/murasaki/experiments/inv30/seqtable.py
"""
import hashlib, json, os, types
_src = open("/home/user/murasaki/experiments/runner8/assembly.py").read().split("def main")[0].replace('"~/w/appworld/data"', '"~/aw/data"')
A = types.ModuleType("A"); exec(_src, A.__dict__)
from appworld.task import Task
D = os.path.expanduser("~/aw/data")
ids = [l.strip() for l in open(D + "/datasets/train.txt") if l.strip()]
sc = {}
for t in ids:
    s = sc.setdefault(t.split("_")[0], {"tasks": [], "hashes": [], "apis": {}})
    s["tasks"].append(t)
    s["hashes"].append(hashlib.sha1(Task.load(t).instruction.strip().encode()).hexdigest()[:12])
    for app, name in A.firsts(A.seq(json.load(open("%s/tasks/%s/ground_truth/api_calls.json" % (D, t))))):
        l = s["apis"].setdefault(app, [])
        if name not in l:
            l.append(name)
json.dump(sc, open("/home/user/murasaki/bench/variants/seq_table.json", "w"), ensure_ascii=False, indent=0)
print(len(sc), "scenarios", sum(len(s["tasks"]) for s in sc.values()), "tasks")
