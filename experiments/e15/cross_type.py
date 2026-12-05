"""E15x 段 1: AppWorld の型が違う課題どうしで、金の解答(値が入った方)がどれだけ共通するか。モデルなし。
出すのは数と id だけ。使い方 (APPWORLD_ROOT を設定): python3 cross_type.py <split> [--json]"""
import re, sys, json, os
from collections import defaultdict, Counter
from appworld import load_task_ids
from appworld.task import Task

STR = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
NUM = re.compile(r"(?<![A-Za-z_0-9])\d+(?:\.\d+)?")
CALL = re.compile(r"apis\.(\w+)\.(\w+)\(")

def norm(line):
    s = line.split("#")[0] if "#" in line and not STR.search(line) else line
    s = re.sub(r"\s+", "", s)
    return NUM.sub("N", STR.sub("S", s))

def seq(code):  # 行の並び (空行とコメント除く)
    return [x for x in (norm(l) for l in code.splitlines() if l.strip() and not l.strip().startswith("#")) if x]

def kgrams(s, k):
    return {tuple(s[i:i+k]) for i in range(len(s)-k+1)}

split = sys.argv[1] if len(sys.argv) > 1 else "dev"
tasks = {}
for tid in load_task_ids(split):
    t = Task.load(task_id=tid, ground_truth_mode="full")
    code = t.ground_truth.compiled_solution_code_body
    s = seq(code)
    api = [m.group(1) + "." + m.group(2) for l in code.splitlines() for m in CALL.finditer(l)]
    tasks[tid] = dict(g=tid.rsplit("_", 1)[0], lines=s, api=api, apps=frozenset(x.split(".")[0] for x in api if x.split(".")[0] not in ("supervisor", "api_docs")))
G = sorted({v["g"] for v in tasks.values()})
def others(g): return [t for t, v in tasks.items() if v["g"] != g]

# 型ごとの行の集合の出現数 (何型に出るか) -> 定型の判定
line_types = defaultdict(set)
for v in tasks.values():
    for l in set(v["lines"]): line_types[l].add(v["g"])
BOIL = {l for l, gs in line_types.items() if len(gs) >= 10}

def cover(items_fn, lib_fn, t, filt=None):
    mine = items_fn(tasks[t])
    if filt is not None: mine = {x for x in mine if filt(x)}
    if not mine: return None
    lib = set().union(*[lib_fn(tasks[o]) for o in others(tasks[t]["g"])])
    return len(mine & lib) / len(mine)

res = {}
def mean(xs): xs = [x for x in xs if x is not None]; return sum(xs) / len(xs) if xs else float("nan")
lines_set = lambda v: set(v["lines"])
res["行 被覆(全行)"] = [cover(lines_set, lines_set, t) for t in tasks]
res["行 被覆(定型除く)"] = [cover(lines_set, lines_set, t, lambda x: x not in BOIL) for t in tasks]
res["定型の行が自分の行に占める割合"] = [len([l for l in set(v["lines"]) if l in BOIL]) / max(1, len(set(v["lines"]))) for v in tasks.values()]
for k in (3, 5):
    kg = lambda v, k=k: kgrams(v["lines"], k)
    res[f"{k}行まとまり 被覆(全)"] = [cover(kg, kg, t) for t in tasks]
    # 定型だけで出来たまとまりを除く
    res[f"{k}行まとまり 被覆(定型除く)"] = [cover(kg, kg, t, lambda x: not all(l in BOIL for l in x)) for t in tasks]
apis = lambda v: set(v["api"])
res["API名 被覆"] = [cover(apis, apis, t) for t in tasks]
bi = lambda v: {tuple(v["api"][i:i+2]) for i in range(len(v["api"])-1)}
res["API二項 被覆"] = [cover(bi, bi, t) for t in tasks]
tri = lambda v: {tuple(v["api"][i:i+3]) for i in range(len(v["api"])-2)}
res["API三項 被覆"] = [cover(tri, tri, t) for t in tasks]
# 列全体が他の型の部分列(連続)になるか
def contig(a, b):
    n = len(a)
    return any(b[i:i+n] == a for i in range(len(b)-n+1)) if n else False
whole = []
for t, v in tasks.items():
    whole.append(any(contig(v["api"], tasks[o]["api"]) for o in others(v["g"])))
res["API列全体が他型の連続部分列"] = [1.0 if w else 0.0 for w in whole]

print("対象", split, "課題", len(tasks), "型", len(G), "定型の行(10型以上に出る):", len(BOIL), "/ 全種", len(line_types))
for k, xs in res.items():
    print(f"{k}: 平均 {mean(xs)*100:.1f}%")

# 型の組 171 通り: 共通の行 / 小さい方の行数 (型ごとに _1 の解答の行集合)
rep = {g: next(v for t, v in tasks.items() if v["g"] == g) for g in G}
def pair_stats(f):
    same, diff = [], []
    for i, a in enumerate(G):
        for b in G[i+1:]:
            sa, sb = f(rep[a]), f(rep[b])
            if filt_none(sa, sb): continue
            r = len(sa & sb) / min(len(sa), len(sb))
            (same if rep[a]["apps"] & rep[b]["apps"] - set() else diff).append(r)
    return same, diff
filt_none = lambda a, b: not a or not b
for name, f in [("行(全)", lines_set), ("行(定型除く)", lambda v: {l for l in v["lines"] if l not in BOIL}), ("3行まとまり", lambda v: kgrams(v["lines"], 3)), ("API名", apis)]:
    s, d = pair_stats(f)
    print(f"組 {name}: アプリが重なる型の組 {len(s)} 平均 {mean(s)*100:.1f}% / 重ならない型の組 {len(d)} 平均 {mean(d)*100:.1f}%")
# 名前の付く部品
def has(pat): return [any(re.search(pat, l) for l in v["lines"]) for v in tasks.values()]
for name, pat in [("login", r"\.login\("), ("page_index(ページ送り)", r"page_index"), ("while(繰り返し)", r"^while"), ("supervisor.show_account_passwords", r"show_account_passwords")]:
    h = has(pat); print(f"部品 {name}: 解答に出る課題 {sum(h)}/{len(h)}")
if "--json" in sys.argv:
    print(json.dumps({k: mean(v) for k, v in res.items()}, ensure_ascii=False))
