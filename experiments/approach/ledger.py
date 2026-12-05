"""docs/approach.md 6.1 と 7 章: お手本の解を「完璧なモデル」として通し、用事の段の帳簿を作る（モデルなし）。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/ledger.py \
      --tokenizer tok/tokenizer.json --runs /mnt/project-files/agentos/appworld/runs --out ledger.json

用事ごとに数えるもの（数字だけ。用事の文面、解、引数の値は出さない）:
  最小（お手本の解から）
    api_calls       お手本が出した API 呼び出し（api_docs を除く。成功したものだけ）
    read_calls      そのうち GET（読む呼び出し）。page_calls はページの引数（page_index）付き
    （supervisor.complete_task は数えない）
    login_calls     ログインと access_token の取得（supervisor の口座の読み出しを含む）
    write_tokens    お手本の具体的なコード（compiled_solution_code_body）から、注釈と空行を除いたトークン
    generic_tokens  変形に共通の手順（solution_code_body、public_data で値を受け取る形）のトークン
    doc_tokens      お手本が使った API の説明（show_api_doc が返す形の JSON）のトークンの和
    rounds_min      1（解は 1 つのプログラムで書ける）。参考に、使ったアプリの数 + 1（アプリごとに説明を 1 回読む想定）も出す
  終わりの条件の形
    kind            state（書く呼び出しがあり答えなし）/ answer（答えだけ）/ both
  変形での使い回し（同じ用事の _1〜_3）
    same_generic    変形どうしで、共通の手順（solution_code）が文字として同じか
    literal_reuse   _1 の具体的なコードを、_2 と _3 の世界でそのまま流して task_completed になるか
                    （［訂正］complete_task まで走り切ったかで、採点を通ったかではない。採点では 16/98。oracle_done も同じく走り切り）
    pd_in_instr     共通の手順に渡す値（public_data の葉）のうち、その変形の依頼文に文字として現れる割合
  4B の実際（runs の記録がある件だけ）
    steps、api_calls、written_tokens、new_read_tokens（read - cached）、finished
"""
import argparse
import glob
import io
import json
import os
import re
import tokenize
from collections import defaultdict

from appworld import AppWorld, load_task_ids
from appworld.requester import _get_api_name_to_doc
from appworld.task import Task
from tokenizers import Tokenizer

LOGIN_APIS = {"login", "access_token_from"}


def strip_comments(code):
    out = []
    try:
        toks = list(tokenize.generate_tokens(io.StringIO(code).readline))
    except (tokenize.TokenError, IndentationError):
        return "\n".join(l for l in code.splitlines() if l.strip() and not l.strip().startswith("#"))
    for t in toks:
        if t.type == tokenize.COMMENT:
            continue
        out.append(t)
    s = tokenize.untokenize(out)
    return "\n".join(l.rstrip() for l in s.splitlines() if l.strip())


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, (list, tuple)):
        for v in x:
            yield from leaves(v)
    elif x is not None and not isinstance(x, bool):
        yield x


def run_code(tid, code, track):
    calls = []
    with AppWorld(task_id=tid, experiment_name="approach_ledger", random_seed=100,
                  load_ground_truth=True, ground_truth_mode="full") as world:
        real = world.requester.request

        def request(_app_name, _api_name, *args, **kw):
            r = real(_app_name, _api_name, *args, **kw)
            if track and kw.get("track") is not False and _app_name != "api_docs":
                calls.append((_app_name, _api_name, sorted(kw.keys())))
            return r

        world.requester.request = request
        try:
            world.execute(code)
        finally:
            world.requester.request = real
        done = world.task_completed()
        instr = world.task.instruction
    return calls, done, instr


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokenizer", required=True)
    ap.add_argument("--runs", default="")
    ap.add_argument("--splits", default="train,dev")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--out", default="ledger.json")
    a = ap.parse_args()
    tok = Tokenizer.from_file(a.tokenizer)
    ntok = lambda s: len(tok.encode(s).ids)

    docs, methods = {}, {}
    ids = [t for s in a.splits.split(",") for t in load_task_ids(s)]
    if a.limit:
        ids = ids[: a.limit]

    def doc(app, api):
        if app not in docs:
            docs[app] = _get_api_name_to_doc(app, include_private_apis=False)
        return docs[app].get(api)

    rows = {}
    gts = {}
    for tid in ids:
        g = Task.load(tid, load_ground_truth=True, ground_truth_mode="full").ground_truth
        gts[tid] = g
        calls, done, instr = run_code(tid, g.compiled_solution_code + "\nsolution(apis, requester)", True)
        used = sorted({(app, api) for app, api, _ in calls})
        n_read = n_page = n_login = n_write = 0
        for app, api, keys in calls:
            d = doc(app, api)
            m = (d or {}).get("method", "GET")
            if api == "complete_task":
                continue
            if api in LOGIN_APIS or (app == "supervisor" and "account_passwords" in api):
                n_login += 1
            elif m == "GET":
                n_read += 1
                n_page += "page_index" in keys
            else:
                n_write += 1
        doc_tokens = sum(ntok(json.dumps(doc(app, api), ensure_ascii=False)) for app, api in used if doc(app, api))
        has_answer = g.answer is not None and str(g.answer).strip() != ""
        kind = "both" if (has_answer and n_write) else ("answer" if has_answer else "state")
        pd = [str(v).strip().lower() for v in leaves(dict(g.public_data or {}))]
        il = instr.lower()
        rows[tid] = dict(
            oracle_done=done, api_calls=len(calls), read_calls=n_read, page_calls=n_page, login_calls=n_login,
            write_calls=n_write, write_tokens=ntok(strip_comments(g.compiled_solution_code_body)),
            generic_tokens=ntok(strip_comments(g.solution_code_body)), doc_tokens=doc_tokens,
            apps=len({app for app, _ in used if app not in ("supervisor",)}), kind=kind,
            difficulty=(g.metadata or {}).get("difficulty"),
            pd_leaves=len(pd), pd_in_instr=sum(1 for v in pd if v and v in il),
        )
        print(tid, json.dumps(rows[tid]), flush=True)

    # 変形での使い回し
    groups = defaultdict(list)
    for tid in ids:
        groups[tid.rsplit("_", 1)[0]].append(tid)
    for sc, tids in groups.items():
        tids.sort()
        base = tids[0]
        for t in tids:
            rows[t]["same_generic"] = gts[t].solution_code == gts[base].solution_code
            if t == base:
                rows[t]["literal_reuse"] = None
                continue
            try:
                _, ok, _ = run_code(t, gts[base].compiled_solution_code + "\nsolution(apis, requester)", False)
            except Exception:
                ok = False
            rows[t]["literal_reuse"] = bool(ok)

    # 4B の実際
    if a.runs:
        seen = set()
        for f in sorted(glob.glob(os.path.join(a.runs, "q35_4b_react*.jsonl"))):
            if "steps" in f or "ctx12k" in f:
                continue
            for line in open(f):
                r = json.loads(line)
                if r["id"] in rows and r["id"] not in seen:
                    seen.add(r["id"])
                    rows[r["id"]]["actual_4b"] = dict(
                        src=os.path.basename(f), steps=r["steps"], api_calls=r["api_calls"],
                        written_tokens=r["written_tokens"], new_read_tokens=r["read_tokens"] - r["cached_tokens"],
                        read_tokens=r["read_tokens"], finished=r["finished"], seconds=r["seconds"])
    json.dump(rows, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
