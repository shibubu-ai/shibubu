"""inv30 q1: I17（手順の組み立て）の上限を、runner 8 の assembly.json の欠けた API ごとに数える（モデルなし）。数と id だけ。
  cd ~/murasaki && python3 -I experiments/inv30/q1.py
欠けた API を 2 つに分けて数える:
  listed（一覧に名前が出ていたのに呼ばない）: 入力に足す形の上限
    A 似た用事の道具の並び: その API が、別の用事（id の前半が違う）のお手本の解に同じアプリで出てくる
    B 呼んだ API の次の候補: モデルが呼んだ API のどれかの直後に、別の用事のお手本でその API が続く
  app_not_listed（そのアプリの一覧を読まない）: 続きを読む形（pager の続き）の上限
    C 一覧を読めば名前が出る（定義上、全部）／ A と同じ判定で、一覧を読まなくても並びだけで出せるか
"""
import glob, json, os, sys
import types
_src = open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "runner8", "assembly.py")).read().split("def main")[0]
_src = _src.replace('"~/w/appworld/data"', '"~/aw/data"')
A = types.ModuleType("A"); exec(_src, A.__dict__)
from collections import Counter, defaultdict

D = os.path.expanduser("~/aw/data/tasks")
orc = {}
for p in glob.glob(os.path.join(D, "*", "ground_truth", "api_calls.json")):
    tid = p.split("/")[-3]
    orc[tid] = A.firsts(A.seq(json.load(open(p))))
rows = json.load(open("bench/results/aw-train-hard12/assembly.json"))
cnt = Counter(); out = []
for r in rows:
    fam = r["id"].split("_")[0]
    other = {t: s for t, s in orc.items() if t.split("_")[0] != fam}
    appset = defaultdict(set); nxt = defaultdict(set)
    for s in other.values():
        for i, a in enumerate(s):
            appset[a[0]].add(a)
            if i:
                nxt[s[i - 1]].add(a)
    called = set(tuple(x.split(".", 1)) for x in r.get("called", [])) if r.get("called") else None
    for k, kind in r["missing_detail"].items():
        app, name = k.split(".", 1); a = (app, name)
        inA = a in appset[app]
        cnt[kind] += 1; cnt[kind + "_A"] += inA
        out.append({"id": r["id"], "arm": r["arm"], "api": k, "kind": kind, "in_other_solutions": inA})
# B は model の呼んだ API が assembly.json に無いので、お手本のうち欠けでない API（= 呼んだ共通分）の直後で数える
for r in rows:
    fam = r["id"].split("_")[0]
    s = orc[r["id"]]
    other = [x for t, x in orc.items() if t.split("_")[0] != fam]
    nx = defaultdict(set)
    for x in other:
        for i in range(1, len(x)):
            nx[x[i - 1]].add(x[i])
    miss = set(tuple(k.split(".", 1)) for k in r["missing_detail"])
    common = [a for a in s if a not in miss]
    for k, kind in r["missing_detail"].items():
        a = tuple(k.split(".", 1))
        b = any(a in nx[c] for c in common)
        cnt[kind + "_B"] += b
        for o in out:
            if o["id"] == r["id"] and o["arm"] == r["arm"] and o["api"] == k:
                o["follows_a_called_api"] = b
res = {"summary": dict(cnt), "rows": out}
json.dump(res, open("experiments/inv30/results/q1.json", "w"), ensure_ascii=False, indent=1)
print(json.dumps(res["summary"], ensure_ascii=False))

# 候補の長さ: A の並び（そのアプリで別の用事の解に出る API）の長さと、アプリの API 総数
tot = Counter()
for s in A.SPECS:
    tot[s[2]] += 1
sizes = []
for r in rows:
    fam = r["id"].split("_")[0]
    for k in r["missing_detail"]:
        app = k.split(".")[0]
        c = {a for t, x in orc.items() if t.split("_")[0] != fam for a in x if a[0] == app}
        sizes.append((len(c), tot[app]))
import statistics as st
print("候補の長さ 中央値", st.median(x for x, _ in sizes), "アプリの API 総数 中央値", st.median(y for _, y in sizes))
