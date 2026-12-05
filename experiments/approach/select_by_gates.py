"""docs/approach.md 9.7 の 3 と SPEC の決め (a): 同じ用事を別の腕で回した記録を「別の試み」とみなし、
採点を見ずに OS の門だけで 1 本選んだときに何件通るかを数える（モデルは回さない）。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/select_by_gates.py \
      --exps pager_easy12,react_easy12[,...] [--ids a_1,b_2] --out sel.json

  --exps は好みの順（門で差がつかないときは前の腕を選ぶ）。各腕は experiments/outputs/<exp>/tasks/<id>/logs/api_calls.jsonl を読む。

門（どれも採点を見ない。モデルの送った呼び出しと依頼文と、最初の状態の世界だけを使う）:
  complete    complete_task（POST /supervisor/message）を呼んで終わった
  answer_form 依頼文が「やる用事」と読めるのに、complete_task に答えを付けた（読みは H23 の決まりに単語の境目の直しを入れたもの）
  repeat      同じ読み（GET の URL と引数が全部同じ）を、間に書き込みを挟まずに 3 回以上送った
  leftover    ページつきで読んだ一覧のどれかで、最後に読んだページの次のページが空でない
              （最初の状態の世界でモデルの呼び出しを順に流し直し、ページつきの読みのたびに次のページを 1 回読む。
               流し直しは手元の写しの世界の中だけで、モデルの回の記録は変えない）
選び方: 門を全部通った腕のうち好みの順で先のもの。全部通る腕がなければ、落ちた門の数が一番少ない腕（同数なら好みの順）。
出すもの（数だけ）: 用事ごとに各腕の門と合否、(1) どれか 1 本でも通った数、(2) 門で選んだ 1 本が通った数、各腕だけの数。
合否は AppWorld の採点（evaluate_task）で、選んだ後の数えにだけ使う。
"""
import argparse
import json
import os
import re
from collections import Counter

from appworld import AppWorld
from appworld.evaluator import evaluate_task

Q_WORDS = ("what", "how", "which", "who", "whom", "whose", "when", "where", "why", "name", "tell", "is", "are",
           "do", "does", "did", "can", "count")


def kind(instruction):
    s = instruction.strip()
    if "?" in s:
        return "answer"
    first = re.split(r"(?<=[.?!])\s+", s)[0].lower()
    words = re.findall(r"[a-z']+", first)
    if not words:
        return "action"
    if words[0] in Q_WORDS or first.startswith("find out"):
        return "answer"
    return "action"


def load_raw(path):
    if not os.path.exists(path):
        return None
    return [json.loads(l) for l in open(path) if l.strip()]


def gates(tid, raw):
    calls = [(r["method"].lower(), r["url"], r.get("data") or {}) for r in raw if not r["url"].startswith("/api_docs")]
    g = {}
    comp = [c for c in calls if c[1] == "/supervisor/message"]
    g["complete"] = bool(comp)
    with AppWorld(task_id=tid, experiment_name="approach_gates", random_seed=100) as w:
        k = kind(w.task.instruction)
        ans = comp[-1][2].get("answer") if comp else None
        g["answer_form"] = not (k == "action" and ans is not None and str(ans).strip() != "")
        reads, rep = Counter(), False
        for c in calls:
            if c[0] != "get":
                reads.clear()  # 書き込みの後の読み直しは、くり返しに数えない
                continue
            kk = json.dumps([c[1], c[2]], sort_keys=True, default=str)
            reads[kk] += 1
            rep = rep or reads[kk] >= 3
        g["repeat"] = not rep
        # 読み残し: 最初の状態の世界で、モデルの呼び出しを順に流し直し（ログインはし直す）、
        # ページつきの読みのたびに次のページを 1 回読んでおく。一覧ごとに最後に読んだページの次が空でなければ読み残し。
        tokens, probe = {}, {}
        for c in calls:
            app = c[1].split("/")[1]
            data = dict(c[2])
            try:
                if c[0] == "post" and c[1].endswith("/auth/token"):
                    r = w.requester.post(c[1], data, raise_on_failure=False, track=False)
                    tokens[app] = (r or {}).get("access_token") if isinstance(r, dict) else None
                    continue
                if c[1] == "/supervisor/message":
                    continue
                if "access_token" in data and tokens.get(app):
                    data["access_token"] = tokens[app]
                getattr(w.requester, c[0])(c[1], data, raise_on_failure=False, track=False)
                if c[0] == "get" and "page_index" in data:
                    key = json.dumps([c[1], {kk: vv for kk, vv in c[2].items() if kk not in ("page_index", "access_token")}],
                                     sort_keys=True, default=str)
                    nxt = dict(data)
                    nxt["page_index"] = int(data["page_index"]) + 1
                    r = w.requester.get(c[1], nxt, raise_on_failure=False, track=False)
                    probe[key] = isinstance(r, list) and len(r) > 0
            except Exception:
                continue
        left = any(probe.values())
        g["leftover"] = not left
    return g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", required=True)
    ap.add_argument("--ids", default="")
    ap.add_argument("--out", default="sel.json")
    a = ap.parse_args()
    exps = a.exps.split(",")
    base = lambda e: os.path.join("experiments", "outputs", e, "tasks")
    if a.ids:
        ids = a.ids.split(",")
    else:
        ids = sorted(set.intersection(*[set(os.listdir(base(e))) for e in exps]))
    rows = {}
    for tid in ids:
        arms = {}
        for e in exps:
            raw = load_raw(os.path.join(base(e), tid, "logs", "api_calls.jsonl"))
            if raw is None:
                continue
            g = gates(tid, raw)
            ok = bool(evaluate_task(tid, e, save_report=False).success)
            arms[e] = dict(gates=g, fails=sum(1 for v in g.values() if not v), passed=ok)
        if not arms:
            continue
        order = [e for e in exps if e in arms]
        pick = min(order, key=lambda e: (arms[e]["fails"], order.index(e)))
        rows[tid] = dict(arms=arms, pick=pick, pick_passed=arms[pick]["passed"],
                         any_passed=any(v["passed"] for v in arms.values()))
        print(tid, json.dumps(rows[tid]), flush=True)
    summ = dict(n=len(rows), any_passed=sum(r["any_passed"] for r in rows.values()),
                gate_pick_passed=sum(r["pick_passed"] for r in rows.values()),
                per_arm={e: sum(1 for r in rows.values() if e in r["arms"] and r["arms"][e]["passed"]) for e in exps})
    print("summary", json.dumps(summ))
    json.dump(dict(summary=summ, rows=rows), open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
