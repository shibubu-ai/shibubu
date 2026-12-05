"""SPEC 20 章の段 Q0（モデルなし）: 量子化を読む量に当てたときの「粗くできる分」を数える。
数字だけを出す（用事の文面、解、値は出さない。P6）。

  cd ~/aw && python /home/user/murasaki/experiments/inv20/q0.py --tokenizer ~/w/models/Qwen3-0.6B/tokenizer.json \
      --runs-glob 'runs/inv10*.jsonl' --logs experiments/outputs --out /home/user/murasaki/experiments/inv20/results/q0.json

(1) お手本の解を「完璧なモデル」として通し、API の戻り値の葉のうち、後の呼び出しの引数か答えに使われた割合（トークンで）。
    葉の判定: 値を文字列にして、後の呼び出しの引数の値（または答え）と同じなら「使われた」。短すぎる値（2 文字未満、0〜9 の数、真偽値）は数えない。
    欄で数える版も出す: 一覧の添字を外した道のり（例 [].id）のどれか 1 つの葉が使われたら、その欄の葉は全部「要る欄」。
    比べる相手: 件数・id・要る欄だけを見せた形（Q1 の「要る欄」の段）のトークン。
(2) 各呼び出しの結果が、何個後の呼び出しまで使われたか（呼び出しの数で）。
(3) お手本が使った API の説明: 全文（show_api_doc の JSON）と「名前と引数の名前と型だけ」のトークン数の比。
(4) 4B の記録（inv10）: 新しく読んだトークンの内訳。最初の指示文、説明を読んだ出力、ほかの結果の出力、残り（自分が書いた分の読み直しと枠）。
"""
import argparse, glob, json, os, re, collections
from appworld import AppWorld, load_task_ids
from appworld.requester import _get_api_name_to_doc
from appworld.task import Task
from tokenizers import Tokenizer


def leaves(x, path=""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, path + "." + str(k))
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from leaves(v, path + "[]")
    else:
        yield path, x


def key(v):
    if v is None or isinstance(v, bool):
        return None
    if isinstance(v, (int, float)):
        return None if (isinstance(v, int) and 0 <= v <= 9) else str(v)
    s = str(v).strip()
    return s.lower() if len(s) >= 2 else None


def run_oracle(tid):
    calls = []
    with AppWorld(task_id=tid, experiment_name="inv20_q0", random_seed=100, load_ground_truth=True, ground_truth_mode="full") as world:
        real = world.requester.request

        def request(_app_name, _api_name, *args, **kw):
            r = real(_app_name, _api_name, *args, **kw)
            if _app_name != "api_docs" and kw.get("track") is not False:
                args_ = {k: v for k, v in kw.items() if k not in ("track",)}
                calls.append((_app_name, _api_name, args_, r))
            return r
        world.requester.request = request
        g = world.task.ground_truth
        try:
            world.execute(g.compiled_solution_code + "\nsolution(apis, requester)")
        finally:
            world.requester.request = real
        return calls, world.task_completed(), g.answer


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--runs-glob", default="")
    ap.add_argument("--logs", default="experiments/outputs")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    nt = lambda s: len(tok.encode(s).ids)
    docs = {}

    def doc(app, api):
        if app not in docs:
            docs[app] = _get_api_name_to_doc(app, include_private_apis=False)
        return docs[app].get(api)

    T = collections.Counter()
    dist = collections.Counter()
    per_task = []
    doc_full = doc_short = 0
    n_ok = 0
    ids = [t for s in a.splits.split(",") for t in load_task_ids(s)]
    for tid in ids:
        try:
            calls, done, answer = run_oracle(tid)
        except Exception as e:
            print("skip", tid, type(e).__name__)
            continue
        if not done:
            continue
        n_ok += 1
        # 後の引数と答えの値の集合（位置つき）
        later = []
        for i, (_, _, args, _) in enumerate(calls):
            later.append({key(v) for _, v in leaves(args)} - {None})
        ans = {key(v) for _, v in leaves(answer)} - {None} if answer is not None else set()
        t_res = t_leaf = t_field = t_coarse = 0
        for i, (app, api, args, r) in enumerate(calls):
            if api == "complete_task" or r is None:
                continue
            res_tok = nt(json.dumps(r, ensure_ascii=False))
            t_res += res_tok
            lv = list(leaves(r))
            used_paths, used_leaves, last_use = set(), [], 0
            for p, v in lv:
                k = key(v)
                if k is None:
                    continue
                hit = [j for j in range(i + 1, len(calls)) if k in later[j]]
                if hit or k in ans:
                    used_paths.add(p); used_leaves.append((p, v))
                    last_use = max([last_use] + [j - i for j in hit] + ([len(calls) - i] if k in ans else []))
            if used_leaves:
                dist[min(last_use, 10)] += 1
            else:
                dist["unused"] += 1
            t_leaf += nt(json.dumps(dict((p, v) for p, v in used_leaves), ensure_ascii=False)) if used_leaves else 0
            # 欄で: 使われた道のりの葉を全部残す
            f = [(p, v) for p, v in lv if p in used_paths]
            t_field += nt(json.dumps([[p.split(".")[-1], v] for p, v in f], ensure_ascii=False)) if f else 0
            # Q1 の「要る欄」の段: 件数 + id 系の欄 + 要る欄
            idp = {p for p, _ in lv if re.search(r"(^|\.)(id|\w+_id)$", p)}
            c = [(p, v) for p, v in lv if p in used_paths or p in idp]
            n_items = len(r) if isinstance(r, list) else 1
            t_coarse += nt(json.dumps({"n": n_items, "fields": [[p.split(".")[-1], v] for p, v in c]}, ensure_ascii=False))
        used_apis = sorted({(app, api) for app, api, _, _ in calls})
        for app, api in used_apis:
            d = doc(app, api)
            if not d:
                continue
            doc_full += nt(json.dumps(d, ensure_ascii=False))
            short = {"name": app + "." + api, "params": [[p.get("name"), p.get("type")] for p in d.get("parameters", [])]}
            doc_short += nt(json.dumps(short, ensure_ascii=False))
        T["result"] += t_res; T["used_leaf"] += t_leaf; T["used_field"] += t_field; T["coarse"] += t_coarse
        per_task.append(dict(id=tid, result_tok=t_res, used_leaf_tok=t_leaf, used_field_tok=t_field, coarse_tok=t_coarse, calls=len(calls)))
    res = {"oracle_tasks": n_ok, "of": len(ids),
           "q1_result_tokens": T["result"], "q1_used_leaf_share": round(T["used_leaf"] / max(1, T["result"]), 4),
           "q1_used_field_share": round(T["used_field"] / max(1, T["result"]), 4),
           "q1_coarse_share": round(T["coarse"] / max(1, T["result"]), 4),
           "q1_task_median_coarse_share": sorted(r["coarse_tok"] / max(1, r["result_tok"]) for r in per_task)[len(per_task) // 2] if per_task else None,
           "q2_last_use_distance_calls": {str(k): v for k, v in sorted(dist.items(), key=lambda x: str(x[0]))},
           "q3_doc_full_tokens": doc_full, "q3_doc_short_tokens": doc_short, "q3_ratio": round(doc_short / max(1, doc_full), 4)}

    # (4) 4B の記録
    if a.runs_glob:
        recs = [json.loads(l) for p in glob.glob(a.runs_glob) if not p.endswith(".claims.jsonl") for l in open(p)]
        B = collections.Counter()
        for r in recs:
            exp_dirs = glob.glob(os.path.join(a.logs, "inv10*", "tasks", r["id"], "logs", "environment_io.md"))
            if not exp_dirs:
                continue
            text = open(exp_dirs[0]).read()
            blocks = re.findall(r"```python\n(.*?)```\n\n```\n(.*?)```", text, re.S)
            new = r["read_tokens"] - r["cached_tokens"]
            o_doc = sum(nt(o) for c, o in blocks if "api_docs" in c)
            o_res = sum(nt(o) for c, o in blocks if "api_docs" not in c)
            B["tasks"] += 1; B["new_read"] += new; B["out_doc"] += o_doc; B["out_result"] += o_res
        if B["tasks"]:
            res["q4_4b"] = {"tasks": B["tasks"], "new_read_tokens": B["new_read"],
                            "share_doc_outputs": round(B["out_doc"] / B["new_read"], 4),
                            "share_result_outputs": round(B["out_result"] / B["new_read"], 4),
                            "share_rest_prompt_and_reread": round(1 - (B["out_doc"] + B["out_result"]) / B["new_read"], 4)}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(res, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(res, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
