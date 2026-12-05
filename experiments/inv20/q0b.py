"""SPEC 20.4 の段 Q0 の追加（モデルなし、数字だけ）。
(5) X1 一覧の中身: お手本の解のコードで、API の結果から選ぶ書き方（for や内包の if、sorted/max/min）を数え、
    「欄 = 値」「欄に含む」「並べて先頭（sorted、max、min）」の形で書ける割合。
    あわせて、一覧を返した呼び出しの全トークンと、後で使われた行（葉が 1 つでも後で使われた要素）だけのトークンの比。
(6) X2 道具の説明: 依頼文の語と、API の名前と説明の語の一致の数で、全アプリの API を並べたとき、
    お手本が使った API が上位 5 個、10 個に入る割合（ログインと supervisor を除いた版も）。

  cd ~/aw && python /home/user/murasaki/experiments/inv20/q0b.py --tokenizer ~/w/models/Qwen3-0.6B/tokenizer.json --out .../q0b.json
"""
import argparse, ast, json, os, re, sys, collections
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from q0 import run_oracle, leaves, key
from appworld import load_task_ids
from appworld.requester import _get_api_name_to_doc
from appworld.task import Task
from tokenizers import Tokenizer

STOP = set("a an the of to in on for and or with my me i is are be by at from that this it as all any each your you do does what which who how many much".split())
words = lambda s: [w for w in re.findall(r"[a-z]+", s.lower()) if w not in STOP and len(w) > 2]


def classify_conditions(code):
    """選ぶ書き方を数える。eq: x[..] == v、contains: v in x[..] や .startswith など、rank: sorted/max/min、other: それ以外の if。"""
    c = collections.Counter()
    tree = ast.parse(code)
    conds = []
    for n in ast.walk(tree):
        if isinstance(n, ast.comprehension):
            conds += n.ifs
        elif isinstance(n, ast.For):
            for b in n.body:
                if isinstance(b, ast.If):
                    conds.append(b.test)
        elif isinstance(n, ast.Call) and isinstance(n.func, ast.Name) and n.func.id in ("sorted", "max", "min") and any(k.arg == "key" for k in n.keywords):
            c["rank"] += 1

    def kind(t):
        if isinstance(t, ast.BoolOp):
            ks = {kind(v) for v in t.values}
            return ks.pop() if len(ks) == 1 else "other"
        if isinstance(t, ast.UnaryOp) and isinstance(t.op, ast.Not):
            return kind(t.operand)
        if isinstance(t, ast.Compare) and len(t.ops) == 1:
            op = t.ops[0]
            if isinstance(op, (ast.Eq, ast.NotEq, ast.Is, ast.IsNot)):
                return "eq"
            if isinstance(op, (ast.In, ast.NotIn)):
                return "contains"
            if isinstance(op, (ast.Lt, ast.LtE, ast.Gt, ast.GtE)):
                return "compare"
        if isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute) and t.func.attr in ("startswith", "endswith"):
            return "contains"
        return "other"
    for t in conds:
        c[kind(t)] += 1
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    nt = lambda s: len(tok.encode(s).ids)
    apps = ["admin", "amazon", "file_system", "gmail", "phone", "simple_note", "splitwise", "spotify", "todoist", "venmo", "supervisor"]
    index = []
    for app in apps:
        try:
            for name, d in _get_api_name_to_doc(app, include_private_apis=False).items():
                index.append(((app, name), set(words(app + " " + name.replace("_", " ") + " " + (d.get("description") or "")))))
        except Exception:
            pass
    C = collections.Counter(); K = collections.Counter(); page_full = page_hit = 0
    n = 0
    for tid in [t for s in a.splits.split(",") for t in load_task_ids(s)]:
        task = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
        try:
            calls, done, answer = run_oracle(tid)
        except Exception:
            continue
        if not done:
            continue
        n += 1
        C.update(classify_conditions(task.ground_truth.compiled_solution_code))
        later = [{key(v) for _, v in leaves(args)} - {None} for _, _, args, _ in calls]
        ans = {key(v) for _, v in leaves(answer)} - {None} if answer is not None else set()
        for i, (_, api, _, r) in enumerate(calls):
            if not isinstance(r, list) or not r:
                continue
            page_full += nt(json.dumps(r, ensure_ascii=False))
            fut = set().union(*later[i + 1:]) | ans if later[i + 1:] else ans
            # 全要素に共通の値（持ち主のメールなど）は、行を選ぶ手がかりにならないので外す
            cnt = collections.Counter(k for it in r for k in {key(v) for _, v in leaves(it)} - {None})
            shared = {k for k, c in cnt.items() if c == len(r) and len(r) > 1}
            hit = [it for it in r if any(key(v) in fut and key(v) not in shared for _, v in leaves(it) if key(v))]
            page_hit += nt(json.dumps(hit, ensure_ascii=False)) if hit else 0
        q = set(words(task.instruction))
        ranked = sorted(index, key=lambda x: -len(q & x[1]))
        top = {k: {x[0] for x in ranked[:k]} for k in (5, 10, 20)}
        used = {(app, api) for app, api, _, _ in calls if api != "complete_task"}
        core = {u for u in used if u[0] != "supervisor" and u[1] not in ("login", "access_token_from")}
        for k in (5, 10, 20):
            K["all_%d" % k] += len(used & top[k]); K["core_%d" % k] += len(core & top[k])
        K["all"] += len(used); K["core"] += len(core)
    sel = C["eq"] + C["contains"] + C["rank"]
    res = {"oracle_tasks": n, "x1_selection_counts": dict(C), "x1_share_writable": round(sel / max(1, sel + C["compare"] + C["other"]), 4),
           "x1_share_writable_with_compare": round((sel + C["compare"]) / max(1, sel + C["compare"] + C["other"]), 4),
           "x1_page_tokens": page_full, "x1_hit_row_tokens": page_hit, "x1_hit_ratio": round(page_hit / max(1, page_full), 4),
           "x2_api_index_size": len(index),
           **{"x2_recall_%s" % k: round(K[k] / max(1, K[k.split("_")[0]]), 4) for k in ("all_5", "all_10", "all_20", "core_5", "core_10", "core_20")}}
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
