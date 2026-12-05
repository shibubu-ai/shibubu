"""docs/approach.md 6.2: 落ちた軌跡で「最初に道を外れた所」の種類を数え、終わりの型と比べる（モデルは回さない）。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/first_divergence.py \
      --exp <モデルを回した experiment 名> [--ids a_1,b_2 ...] --out fd.json

読むもの: experiments/outputs/<exp>/tasks/<id>/logs/api_calls.jsonl（モデルが実際に送った呼び出し）。
比べる相手: お手本の解を、別の experiment 名（approach_fd_oracle）で流し直した同じファイル。
出すもの: 用事ごとの種類と、最初に外れた呼び出しの番号だけ（用事の文面、引数の値は出さない）。

種類（呼び出しの列を、api_docs と access_token を除いて比べる）:
  extra_write    お手本にない書き込み（同じ URL で引数が違うものは wrong_args_write）
  missed_page    お手本がめくった一覧（URL とページ以外の引数が同じ）を、お手本より手前のページで止めた
  unread         お手本が読んだ URL を一度も読んでいない（id を含む URL は形に直して比べる）
  missing_write  お手本の書き込みが無い
  answer_form    状態を変える用事（お手本の答えが空）なのに、complete_task に答えを付けた
  answer_wrong   答えを返す用事で、答えが違う（大文字小文字と前後の空白は無視）
  no_complete    complete_task を呼ばずに終わった（上限など）
最初に外れた所: 各種類が「表に出た」呼び出しの番号の一番小さいもの。
  extra_write / wrong_args_write はその呼び出し、missed_page はその一覧の最後に読んだページの次の呼び出し、
  unread / missing_write / answer_* / no_complete は complete_task の呼び出し（無ければ列の終わり）。
同じ番号に複数の種類が出たら、上の並びの順で先のものを取る。

採点に効く違いだけを数える（2026-12-01 追記。字の上の違いを拾わないため）:
  AppWorld の採点（evaluate_task）をその experiment に当て、落ちた確かめを見る。
  落ちた確かめが「答えが合う」（test.answer）だけなら、状態の確かめは全部通っているので、
  書き込みの種類（extra_write、wrong_args_write、missing_write）は採点に効いていないとみなして外す。
  このとき原因の候補は、読み（missed_page、unread）と答え（answer_*、no_complete）だけ。
  出力には first（採点に効く違い）と first_literal（字の上の違い、前の数え方）の両方を出す。
  落ちた確かめの数（state_fails、answer_fails）は数だけ出し、確かめの文面は出さない。
"""
import argparse
import json
import os
import re
from collections import Counter, defaultdict

from appworld import AppWorld
from appworld.task import Task
from appworld.evaluator import evaluate_task

ORDER = ["extra_write", "wrong_args_write", "missed_page", "unread", "missing_write",
         "answer_form", "answer_wrong", "no_complete"]
WRITE_KINDS = ("extra_write", "wrong_args_write", "missing_write")
ID_RE = re.compile(r"/\d+(?=/|$)")


def load_calls(path):
    out = []
    if not os.path.exists(path):
        return None
    for line in open(path):
        r = json.loads(line)
        url = r["url"]
        if url.startswith("/api_docs"):
            continue
        data = {k: v for k, v in (r.get("data") or {}).items() if k != "access_token"}
        out.append((r["method"].lower(), url, data))
    return out


def shape(url):
    return ID_RE.sub("/{id}", url)


def key(data, drop=("page_index", "page_limit")):
    return json.dumps({k: v for k, v in data.items() if k not in drop}, sort_keys=True, default=str)


def oracle_calls(tid):
    t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
    with AppWorld(task_id=tid, experiment_name="approach_fd_oracle", random_seed=100,
                  load_ground_truth=True, ground_truth_mode="full") as w:
        w.execute(t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)")
    return t.ground_truth.answer


def classify(model, oracle, gold_answer, drop=()):
    is_complete = lambda c: c[1] == "/supervisor/message"  # supervisor.complete_task の path
    m_complete = next((i for i, c in enumerate(model) if is_complete(c)), None)
    end_idx = m_complete if m_complete is not None else len(model)
    hits = defaultdict(list)

    o_writes = Counter((c[0], c[1], key(c[2], ())) for c in oracle if c[0] != "get" and not is_complete(c))
    o_write_urls = {(c[0], shape(c[1])) for c in oracle if c[0] != "get" and not is_complete(c)}
    left = o_writes.copy()
    for i, c in enumerate(model):
        if c[0] == "get" or is_complete(c) or c[1].endswith("/auth/token"):
            continue
        k = (c[0], c[1], key(c[2], ()))
        if left[k] > 0:
            left[k] -= 1
        elif (c[0], shape(c[1])) in o_write_urls:
            hits["wrong_args_write"].append(i)
        else:
            hits["extra_write"].append(i)
    if sum(left.values()) > 0:
        hits["missing_write"].append(end_idx)

    o_pages, m_pages, m_last = {}, {}, {}
    for c in oracle:
        if c[0] == "get" and "page_index" in c[2]:
            k = (c[1], key(c[2]))
            o_pages[k] = max(o_pages.get(k, -1), int(c[2]["page_index"]))
    for i, c in enumerate(model):
        if c[0] == "get" and "page_index" in c[2]:
            k = (c[1], key(c[2]))
            try:
                p = int(c[2]["page_index"])
            except (TypeError, ValueError):
                continue
            m_pages[k] = max(m_pages.get(k, -1), p)
            m_last[k] = i
    for k, mx in o_pages.items():
        if k in m_pages and m_pages[k] < mx:
            hits["missed_page"].append(min(m_last[k] + 1, end_idx))

    m_shapes = {shape(c[1]) for c in model if c[0] == "get"}
    o_read_shapes = {shape(c[1]) for c in oracle if c[0] == "get" and not c[1].startswith("/supervisor")}
    if o_read_shapes - m_shapes:
        hits["unread"].append(end_idx)

    gold = None if gold_answer is None or str(gold_answer).strip() == "" else str(gold_answer).strip().lower()
    if m_complete is None:
        hits["no_complete"].append(end_idx)
    else:
        ans = model[m_complete][2].get("answer")
        ans = None if ans is None or str(ans).strip() == "" else str(ans).strip().lower()
        if gold is None and ans is not None:
            hits["answer_form"].append(end_idx)
        elif gold is not None and ans != gold:
            hits["answer_wrong"].append(end_idx)

    for k in drop:
        hits.pop(k, None)
    if not hits:
        return None, {}, len(model)
    first = min(hits.items(), key=lambda kv: (min(kv[1]), ORDER.index(kv[0])))
    return first[0], {k: len(v) for k, v in hits.items()}, min(first[1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exp", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="fd.json")
    a = ap.parse_args()
    base = os.path.join("experiments", "outputs", a.exp, "tasks")
    ids = a.ids.split(",") if a.ids else sorted(os.listdir(base))
    rows = {}
    for tid in ids:
        model = load_calls(os.path.join(base, tid, "logs", "api_calls.jsonl"))
        if model is None:
            continue
        gold = oracle_calls(tid)
        oracle = load_calls(os.path.join("experiments", "outputs", "approach_fd_oracle", "tasks", tid, "logs", "api_calls.jsonl"))
        tr = evaluate_task(tid, a.exp, save_report=False)
        is_ans = lambda f: "test.answer(" in (f.get("trace") or "") or "answers match" in (f.get("requirement") or "")
        answer_fails = sum(1 for f in tr.failures if is_ans(f))
        state_fails = len(tr.failures) - answer_fails
        lit, kinds, lit_at = classify(model, oracle, gold)
        drop = WRITE_KINDS if (state_fails == 0 and answer_fails > 0) else ()
        first, kinds_g, at = classify(model, oracle, gold, drop)
        rows[tid] = dict(first=first, first_at=at, kinds=kinds_g, first_literal=lit, first_literal_at=lit_at,
                         kinds_literal=kinds, state_fails=state_fails, answer_fails=answer_fails,
                         passed=tr.success, model_calls=len(model), oracle_calls=len(oracle))
        print(tid, json.dumps(rows[tid]), flush=True)
    json.dump(rows, open(a.out, "w"), indent=1)
    print("first:", dict(Counter(r["first"] for r in rows.values())))
    print("first_literal:", dict(Counter(r["first_literal"] for r in rows.values())))


if __name__ == "__main__":
    main()
