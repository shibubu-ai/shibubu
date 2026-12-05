"""inv30 q2: I17-A の 1 往復の確かめ。欠けた API（一覧に名前が出ていたのに呼ばない 27 個）の場面で、
同じアプリの「別の用事のお手本の解に出る API の並び」を見せて、次の API を選ばせる。4B、温度 0、1 回きり（調整なし）。
場面: 依頼文 + すでに呼んだお手本の API（お手本の並びで、その欠けより前の分）+ 候補の名前（並びはお手本の出る順の初出順）。
出力は数と id だけ。依頼文は保存しない。
  cd ~/aw && python3 -I /home/user/murasaki/experiments/inv30/q2.py   (llama-server が 8099 で動いていること)
"""
import glob, json, os, sys, types, urllib.request
from collections import Counter
HERE = "/home/user/murasaki/experiments/inv30"
_src = open("/home/user/murasaki/experiments/runner8/assembly.py").read().split("def main")[0].replace('"~/w/appworld/data"', '"~/aw/data"')
A = types.ModuleType("A"); exec(_src, A.__dict__)
from appworld.task import Task
D = os.path.expanduser("~/aw/data/tasks")
orc = {p.split("/")[-3]: A.firsts(A.seq(json.load(open(p)))) for p in glob.glob(D + "/*/ground_truth/api_calls.json")}
rows = json.load(open("/home/user/murasaki/bench/results/aw-train-hard12/assembly.json"))


def ask(prompt):
    b = {"messages": [{"role": "user", "content": prompt}], "temperature": 0, "max_tokens": 30, "seed": 100}
    r = urllib.request.Request("http://127.0.0.1:8099/v1/chat/completions", json.dumps(b).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=600))["choices"][0]["message"]["content"].strip()


res, out = Counter(), []
for r in rows:
    fam = r["id"].split("_")[0]
    s = orc[r["id"]]
    miss = {tuple(k.split(".", 1)) for k in r["missing_detail"]}
    instr = Task.load(r["id"]).instruction
    for k, kind in r["missing_detail"].items():
        if kind != "listed":
            continue
        a = tuple(k.split(".", 1))
        pre = [x for x in s[:s.index(a)] if x not in miss]
        cand = []
        for t, x in orc.items():
            if t.split("_")[0] != fam:
                for y in x:
                    if y[0] == a[0] and y not in cand and y not in pre:
                        cand.append(y)
        res["scenes"] += 1
        res["gold_in_cand"] += a in cand
        names = [y[1] for y in cand]
        p = ("Task: %s\n\nAPIs already called: %s\n\nAPIs used in similar tasks on the %s app: %s\n\n"
             "Which API should be called next to make progress on the task? Answer with one API name only.") % (
            instr, ", ".join("%s.%s" % x for x in pre) or "(none)", a[0], ", ".join(names))
        ans = ask(p)
        ok = a[1] in ans and (sum(n in ans for n in names) <= 1 or ans.strip().strip("`'\" .") == a[1])
        res["correct"] += ok
        out.append({"id": r["id"], "arm": r["arm"], "api": k, "n_cand": len(cand), "gold_in_cand": a in cand, "correct": bool(ok)})
        print(out[-1], flush=True)
json.dump({"summary": dict(res), "rows": out}, open(HERE + "/results/q2.json", "w"), ensure_ascii=False, indent=1)
print(dict(res))
