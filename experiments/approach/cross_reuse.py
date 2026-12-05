"""spec 2 の頼み（2026-12-01）: 用事をまたぐ使い回しの上限。モデルなし。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/cross_reuse.py --out cross.json

お手本の解を流し直し、呼び出しの API の名前の列（app.api。値は見ない。api_docs と complete_task は除く）を用事ごとに取る。
(1) 覆える割合: train の用事を id の順に 1 件ずつためていき、dev の各用事の呼び出しのうち、
    「ためた用事に出た長さ L の部分列」のどれかの中に入る呼び出しの割合（呼び出しの重み）。L = 2、3、5。
    列は 2 通り: raw（そのまま）と collapsed（同じ API が続く所を 1 つに。めくりの繰り返しで水増ししないため）。
    曲線: ためた件数 0、1、2、5、10、20、30、45、60、90 での値。
    参考: 前置き（ログインとめくり）を除いた呼び出しだけで数えた値も出す。
    用事ごと（大きい用事に引っ張られないため）: train を全部ためたときの、dev の用事ごとの覆える割合の中央値、50% 以上の用事の割合、0 の用事の割合。
(2) 前置きの割合: 全呼び出しのうち、ログイン（auth/token、supervisor の account_passwords と profile）、
    めくり（page_index つきの読み）、その和。
出すもの: 数だけ。
"""
import argparse
import json

from appworld import AppWorld, load_task_ids
from appworld.task import Task

LOGIN = {"login", "show_account_passwords", "show_profile"}
_DOCS = {}


def method(app, api):
    from appworld.requester import _get_api_name_to_doc
    if app not in _DOCS:
        _DOCS[app] = _get_api_name_to_doc(app, include_private_apis=True)
    return (_DOCS[app].get(api) or {}).get("method", "GET")


def seq(tid):
    t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
    out = []
    with AppWorld(task_id=tid, experiment_name="approach_cross", random_seed=100,
                  load_ground_truth=True, ground_truth_mode="full") as w:
        real = w.requester.request

        def request(_app_name, _api_name, *args, **kw):
            r = real(_app_name, _api_name, *args, **kw)
            if kw.get("track") is not False and _app_name != "api_docs" and _api_name != "complete_task":
                kind = "login" if _api_name in LOGIN else ("page" if "page_index" in kw else "other")
                out.append((f"{_app_name}.{_api_name}", kind, method(_app_name, _api_name)))
            return r

        w.requester.request = request
        w.execute(t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)")
        w.requester.request = real
        ok = w.task_completed()
    return out, ok


def collapse(s):
    out = []
    for x in s:
        if not out or out[-1][0] != x[0]:
            out.append(x)
    return out


def grams(names, L):
    return {tuple(names[i:i + L]) for i in range(len(names) - L + 1)}


def covered(names, bank, L):
    cov = [False] * len(names)
    for i in range(len(names) - L + 1):
        if tuple(names[i:i + L]) in bank:
            for j in range(i, i + L):
                cov[j] = True
    return cov


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="cross.json")
    ap.add_argument("--from-seqs", default="", help="前に --seqs で書いた列から数える（流し直さない）")
    ap.add_argument("--seqs", default="", help="用事ごとの API の名前の列を書く先（手元だけ。値は入らない）")
    a = ap.parse_args()
    S = {}
    if a.from_seqs:
        S = json.load(open(a.from_seqs))
    for split in (() if a.from_seqs else ("train", "dev")):
        for tid in load_task_ids(split):
            s, ok = seq(tid)
            if ok:
                S[tid] = dict(split=split, seq=s)
    if a.seqs and not a.from_seqs:
        json.dump(S, open(a.seqs, "w"))
    train = sorted(t for t, v in S.items() if v["split"] == "train")
    dev = sorted(t for t, v in S.items() if v["split"] == "dev")
    res = {"n_train": len(train), "n_dev": len(dev)}

    allc = [c for v in S.values() for c in v["seq"]]
    n = len(allc)
    res["prefix_share"] = dict(calls=n, login=sum(x[1] == "login" for x in allc) / n,
                               page=sum(x[1] == "page" for x in allc) / n,
                               login_or_page=sum(x[1] in ("login", "page") for x in allc) / n)
    devc = [c for t in dev for c in S[t]["seq"]]
    res["prefix_share_dev"] = dict(calls=len(devc), login_or_page=sum(x[1] in ("login", "page") for x in devc) / len(devc))

    steps = [0, 1, 2, 5, 10, 20, 30, 45, 60, len(train)]
    for mode in ("raw", "collapsed"):
        for L in (2, 3, 5):
            curve = []
            for m in steps:
                bank = set()
                for t in train[:m]:
                    s = S[t]["seq"] if mode == "raw" else collapse(S[t]["seq"])
                    bank |= grams([x[0] for x in s], L)
                tot = cov_n = tot_np = cov_np = 0
                for t in dev:
                    s = S[t]["seq"] if mode == "raw" else collapse(S[t]["seq"])
                    names = [x[0] for x in s]
                    cv = covered(names, bank, L)
                    tot += len(names)
                    cov_n += sum(cv)
                    for x, c in zip(s, cv):
                        if x[1] == "other":
                            tot_np += 1
                            cov_np += c
                curve.append(dict(train_tasks=m, covered=round(cov_n / tot, 4),
                                  covered_non_prefix=round(cov_np / tot_np, 4) if tot_np else None))
            res[f"{mode}_L{L}"] = curve
            per = []
            for t in dev:
                s2 = S[t]["seq"] if mode == "raw" else collapse(S[t]["seq"])
                names = [x[0] for x in s2]
                if names:
                    per.append(sum(covered(names, bank, L)) / len(names))
            per.sort()
            res[f"{mode}_L{L}_per_task"] = dict(median=round(per[len(per) // 2], 4),
                                               ge50=round(sum(p >= 0.5 for p in per) / len(per), 4),
                                               zero=round(sum(p == 0 for p in per) / len(per), 4))
            print(mode, L, curve[-1], flush=True)
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["prefix_share"]), json.dumps(res["prefix_share_dev"]))


if __name__ == "__main__":
    main()
