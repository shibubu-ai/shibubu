"""E15 段 0: AppWorld の同じ型の組 (_1、_2、_3) で、金の解答の行のうち組の中で共通する行の比率を数える。モデルなし。
行は空白を詰め、コメントと空行を除く。マスクあり: 文字列の値を S、数を N に伏せる (課題固有の値を比べない)。マスクなしも参考に出す。
共通 = 組の 3 つ全部に出てくる行 (行の集合で比べる)。比率 A = 共通 / 和集合、比率 B = 共通 / 3 つの行数の平均 (集合の大きさ)。
出すのは数と id だけ (行の中身は出さない)。使い方 (AppWorld の data のある場所で): python3 common_lines.py <split> [--json]"""
import re, sys, json
from collections import defaultdict
from appworld import load_task_ids
from appworld.task import Task

STR = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
NUM = re.compile(r"(?<![A-Za-z_0-9])\d+(?:\.\d+)?")

def norm(line, mask):
    s = line.split("#")[0] if "#" in line and not STR.search(line) else line
    s = re.sub(r"\s+", "", s)
    if mask:
        s = NUM.sub("N", STR.sub("S", s))
    return s

def lines(code, mask):
    return {norm(l, mask) for l in code.splitlines() if l.strip() and not l.strip().startswith("#")} - {""}

import os
KIND = os.environ.get("E15_KIND", "compiled_solution_code_body")  # solution_code_body は値が穴のままの鋳型で、組の中で同じになる。既定は値が入った方
split = sys.argv[1] if len(sys.argv) > 1 else "dev"
groups = defaultdict(dict)
for tid in load_task_ids(split):
    g = Task.load(task_id=tid, ground_truth_mode="full").ground_truth
    groups[tid.rsplit("_", 1)[0]][tid] = getattr(g, KIND)
out = {}
for mask in (True, False):
    rows = []
    for base, d in sorted(groups.items()):
        if len(d) < 3:
            continue
        sets = [lines(c, mask) for c in d.values()]
        inter = set.intersection(*sets); uni = set.union(*sets)
        rows.append((base, len(d), len(inter), len(uni), sum(map(len, sets)) / len(sets)))
    A = [r[2] / r[3] for r in rows]; B = [r[2] / r[4] for r in rows]
    tot_i = sum(r[2] for r in rows); tot_u = sum(r[3] for r in rows); tot_m = sum(r[4] for r in rows)
    out["mask" if mask else "nomask"] = dict(groups=len(rows), mean_A=sum(A) / len(A), mean_B=sum(B) / len(B), pooled_A=tot_i / tot_u, pooled_B=tot_i / tot_m,
        ge60_B=sum(b >= 0.6 for b in B), lt30_B=sum(b < 0.3 for b in B), per_group=[(r[0], r[2], r[3], round(r[2] / r[4], 3)) for r in rows])
print("組が 3 つ揃わない分は除く。組の数 (マスクあり):", out["mask"]["groups"], "/ 全体", len(groups))
for k, v in out.items():
    print(k, {x: (round(y, 3) if isinstance(y, float) else y) for x, y in v.items() if x != "per_group"})
if "--json" in sys.argv:
    print(json.dumps(out["mask"]["per_group"]))
