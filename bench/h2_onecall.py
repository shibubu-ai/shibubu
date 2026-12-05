"""H2 の 1 回呼び出し版 (SPEC 0.7.1): 同じ BFCL の問いで、
  a) 温度 0 で 1 回書いた正解率
  b) 温度 0.7 で 3 回書いて、どれかが正解の割合 (選び方の上限)
  c) 3 回のうち、形式と型の検査 (正解は見ない) を最初に通った物を選んだときの正解率 (どれも通らなければ 1 回目)
を出す。検査: 呼んだ関数が定義にある、引数が辞書、必須の引数がそろう、定義にない引数がない、値の型と enum が定義に合う。呼ばない答えも通る。
  python3 bench/h2_onecall.py RUN_ID_ONCE RUN_ID_THREE
"""
import json, os, sys, math
from collections import defaultdict
HERE = os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0, HERE)
import bfcl
RUNS = os.path.join(HERE, "results", "runs")

def rows(run_id):
    out = []
    for fn in sorted(os.listdir(os.path.join(RUNS, run_id))):
        if fn.endswith(".jsonl"):
            out += [json.loads(l) for l in open(os.path.join(RUNS, run_id, fn))]
    return out

QS = {}
def question(qid):
    sub = qid.rsplit("_", 1)[0]
    if sub not in QS:
        QS[sub] = {q["id"]: q for q in bfcl._get("BFCL_v3_%s.json" % sub)}
    return QS[sub][qid]

PY = {"string": str, "integer": int, "number": (int, float), "float": (int, float), "boolean": bool, "array": (list, tuple), "tuple": (list, tuple), "dict": dict, "object": dict}
def type_ok(v, spec):
    t = spec.get("type")
    if t in PY:
        if t in ("integer", "number", "float") and isinstance(v, bool): return False
        if not isinstance(v, PY[t]): return False
    if "enum" in spec and v not in spec["enum"]: return False
    return True

def check(calls, functions):
    for c in calls or []:
        if not isinstance(c, dict) or len(c) != 1: return False
        (name, args), = c.items()
        f = next((f for f in functions if bfcl._norm_name(f["name"]) == bfcl._norm_name(name)), None)
        if f is None or not isinstance(args, dict): return False
        props = f["parameters"].get("properties", {})
        if any(r not in args for r in f["parameters"].get("required", [])): return False
        for k, v in args.items():
            if k not in props or not type_ok(v, props[k]): return False
    return True

def wilson(k, n, z=1.96):
    if n == 0: return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d * 100, (c + h) / d * 100)

once = {r["id"]: r for r in rows(sys.argv[1])}
three = defaultdict(list)
for r in rows(sys.argv[2]): three[r["id"]].append(r)
ids = sorted(set(once) & set(three)); n = len(ids)
a = sum(once[i]["ok"] for i in ids)
b = sum(any(r["ok"] for r in three[i]) for i in ids)
c = 0; passed = 0
for i in ids:
    reps = sorted(three[i], key=lambda r: r["rep"]); fs = question(i)["function"]
    pick = next((r for r in reps if check(r.get("calls"), fs)), None)
    passed += pick is not None
    c += (pick or reps[0])["ok"]
for name, k in (("a 1 回 (温度 0)", a), ("b 3 回のどれか (上限)", b), ("c 検査で選ぶ", c)):
    lo, hi = wilson(k, n); print("%-22s %2d/%d = %5.1f%%  [%.1f〜%.1f]" % (name, k, n, 100 * k / n, lo, hi))
print("検査を通った物が 3 回のうちにあった問い: %d/%d" % (passed, n))
