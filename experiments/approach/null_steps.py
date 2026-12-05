"""spec 2 の頼み（2026-12-01 06:13Z、SPEC 0.8 と 19.5 の段 0）: 「当然あったもの」をなくせる分の上限。モデルなし。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/null_steps.py --out null.json [--calls calls.json]

お手本の解を train と dev で流し直し、呼び出しごとに (app.api, method, 引数) を取る（api_docs と complete_task は除く。
認証の値は "<tok>" に置き換える）。手元に書く --calls には引数の値が入るので、リポジトリと共有の置き場には置かない。

(1) 毎歩モデルを呼ぶのをなくす: 次の操作も引数の値も 1 通りに決まる歩の割合。表は train だけで作り、dev で数える。
    次の操作が決まる: 前の操作（始まりは <s>）から train で見た次の操作が 1 種類だけで、2 回以上見ている。
    引数の値が決まる（引数ごと。全部決まれば歩が決まる）:
      access_token        認証の値（ログインの返事から決まる）
      page_index          同じ API の前の呼び出しの +1、または前に同じ API がなく 0
      前の呼び出しの写し    同じ API の直前の呼び出しと同じ値（めくりの続き）
      定数                train でこの API のこの引数が 1 通りの値だけ、2 回以上
    ログイン（auth/token と supervisor の account_passwords、profile）は、どの引数も OS が持つ値なので決まるとみなす。
    めくりの続き（同じ API を page_index +1 で）は、続けるかが前の返事で決まるので別に数える（both_or_page_cont）。
    めくりはもう言語（pager）がなくしているので、めくりでない読みだけの割合も出す（nonpage_both）。
    参考（決まるとは数えない）: 値が前の返事の中に文字として出ていた（写せば足りるが、どれを写すかは選ぶ）。
    読み（GET）と書き込み（GET 以外）を分けて出す。
(2) 認証の値を書くのをなくす: お手本のコード（コメント除く）のトークンのうち、ログインの呼び出しと access_token の引数に使う分。
    4B 側（書いたトークンのうちの認証の分、認証の誤りの往復）は各箱のモデルの記録が要る（ここには無い）。
(3) 用事ごとに調べ直すのをなくす: 同じ場面（id の _ の前）の別の用事が、同じ API・同じ引数（認証の値を除く）の読みを
    くり返している割合（読みの呼び出しの重み）。train と dev を合わせて場面ごとに。
    写しの世界は用事ごとに違うので、同じ読みでも返事が同じとは限らない。返事も同じだった割合も出す。
"""
import argparse
import io
import json
import re
import tokenize
from collections import Counter, defaultdict

LOGIN = {"login", "show_account_passwords", "show_profile"}


def method(app, api, _D={}):
    from appworld.requester import _get_api_name_to_doc
    if app not in _D:
        _D[app] = _get_api_name_to_doc(app, include_private_apis=True)
    return (_D[app].get(api) or {}).get("method", "GET")


def norm(v):
    return json.dumps(v, sort_keys=True, default=str)


def calls_of(tid):
    from appworld import AppWorld
    from appworld.task import Task
    t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
    out = []
    with AppWorld(task_id=tid, experiment_name="approach_null", random_seed=100,
                  load_ground_truth=True, ground_truth_mode="full") as w:
        real = w.requester.request

        def request(_app_name, _api_name, *args, **kw):
            r = real(_app_name, _api_name, *args, **kw)
            if kw.get("track") is not False and _app_name != "api_docs" and _api_name != "complete_task":
                a = {k: ("<tok>" if k in ("access_token", "password") else v) for k, v in kw.items()
                     if k not in ("track", "raise_on_failure")}
                out.append(dict(op=f"{_app_name}.{_api_name}", m=method(_app_name, _api_name), args=a,
                                resp=norm(r)[:20000]))
            return r

        w.requester.request = request
        w.execute(t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)")
        w.requester.request = real
        from appworld.evaluator import evaluate_task  # noqa: F401 (合否は使わない。流れた列だけ)
        code = t.ground_truth.compiled_solution_code
    return out, code


def code_tokens(code, tok):
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
        body = tokenize.untokenize(toks)
    except Exception:
        body = code
    lines = body.splitlines()
    tot = sum(len(tok.encode(l + "\n").ids) for l in lines)
    auth = 0
    for l in lines:
        if re.search(r"\.login\(|show_account_passwords|show_profile|access_token", l):
            # 行の中で認証の部分だけ: login / passwords の行は丸ごと、access_token=... は引数の分だけ
            if re.search(r"\.login\(|show_account_passwords|show_profile", l):
                auth += len(tok.encode(l + "\n").ids)
            else:
                for m in re.finditer(r",?\s*access_token\s*=\s*[^,)]+", l):
                    auth += len(tok.encode(m.group(0)).ids)
    return tot, auth


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="null.json")
    ap.add_argument("--calls", default="", help="流し直した列の置き場（手元だけ）。あれば読み、なければ書く")
    ap.add_argument("--tok", default="/home/user/aw/tok/tokenizer.json")
    a = ap.parse_args()
    import os
    if a.calls and os.path.exists(a.calls):
        C = json.load(open(a.calls))
    else:
        from appworld import load_task_ids
        C = {}
        for split in ("train", "dev"):
            for tid in load_task_ids(split):
                try:
                    s, code = calls_of(tid)
                except Exception as ex:
                    print("skip", tid, repr(ex)[:80], flush=True)
                    continue
                C[tid] = dict(split=split, calls=s, code=code)
                print(tid, len(s), flush=True)
        if a.calls:
            json.dump(C, open(a.calls, "w"))
    tr = {t: v for t, v in C.items() if v["split"] == "train"}
    dv = {t: v for t, v in C.items() if v["split"] == "dev"}
    res = dict(n_train=len(tr), n_dev=len(dv))

    # (1) 表を train で作る
    nxt = defaultdict(Counter)
    vals = defaultdict(Counter)
    for v in tr.values():
        prev = "<s>"
        for c in v["calls"]:
            nxt[prev][c["op"]] += 1
            prev = c["op"]
            for k, x in c["args"].items():
                vals[(c["op"], k)][norm(x)] += 1

    def det_op(prev, op):
        c = nxt.get(prev)
        return bool(c) and len(c) == 1 and op in c and c[op] >= 2

    def det_args(c, last_same):
        if c["op"].split(".")[1] in LOGIN:
            return True, []
        why = []
        for k, x in c["args"].items():
            if k == "access_token":
                continue
            if k == "page_index":
                pi = int(x) if str(x).lstrip("-").isdigit() else None
                if (last_same is None and pi == 0) or (last_same is not None and pi is not None and
                                                       int(last_same["args"].get("page_index", -1)) + 1 == pi):
                    continue
                why.append(k)
                continue
            if last_same is not None and norm(last_same["args"].get(k)) == norm(x):
                continue
            vv = vals.get((c["op"], k))
            if vv and len(vv) == 1 and norm(x) in vv and vv[norm(x)] >= 2:
                continue
            why.append(k)
        return not why, why

    def count(D):
        st = {"read": Counter(), "write": Counter()}
        for v in D.values():
            prev, last, resp_seen = "<s>", {}, ""
            for c in v["calls"]:
                kind = "read" if c["m"] == "GET" else "write"
                o = det_op(prev, c["op"])
                ok_a, why = det_args(c, last.get(c["op"]))
                s = st[kind]
                s["steps"] += 1
                s["op_det"] += o
                s["args_det"] += ok_a
                s["both"] += o and ok_a
                # めくりの続き（同じ API を page_index +1 で）: 続けるかは前の返事が空かで決まるので、ランタイムが決められる
                paged = "page_index" in c["args"]
                cont = paged and c["op"] == prev and ok_a
                s["both_or_page_cont"] += (o and ok_a) or cont
                if not paged:
                    s["nonpage_steps"] += 1
                    s["nonpage_both"] += o and ok_a
                if not ok_a:
                    # 参考: 決まらなかった値が、前の返事のどこかに文字として出ていたか
                    if all(norm(c["args"].get(k)).strip('"') in resp_seen for k in why):
                        s["args_in_prev_resp"] += 1
                prev = c["op"]
                last[c["op"]] = c
                resp_seen += c["resp"]
        return {k: dict(steps=v["steps"], op_det=round(v["op_det"] / max(v["steps"], 1), 4),
                        args_det=round(v["args_det"] / max(v["steps"], 1), 4),
                        both=round(v["both"] / max(v["steps"], 1), 4),
                        args_undet_but_in_prev_resp=round(v["args_in_prev_resp"] / max(v["steps"], 1), 4),
                        both_or_page_cont=round(v["both_or_page_cont"] / max(v["steps"], 1), 4),
                        nonpage_steps=v["nonpage_steps"],
                        nonpage_both=round(v["nonpage_both"] / max(v["nonpage_steps"], 1), 4))
                for k, v in st.items()}

    res["Q1_dev"] = count(dv)
    res["Q1_train_insample"] = count(tr)

    # (2) お手本のコードのトークンのうち認証の分
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(a.tok)
    tot = auth = 0
    per = []
    for v in C.values():
        t_, a_ = code_tokens(v["code"], tok)
        tot += t_
        auth += a_
        if t_:
            per.append(a_ / t_)
    per.sort()
    ncalls = sum(len(v["calls"]) for v in C.values())
    nlogin = sum(1 for v in C.values() for c in v["calls"] if c["op"].split(".")[1] in LOGIN)
    ntok = sum(1 for v in C.values() for c in v["calls"] if "access_token" in c["args"])
    res["Q2_gold"] = dict(code_tokens=tot, auth_tokens=auth, auth_share=round(auth / tot, 4),
                          per_task_median=round(per[len(per) // 2], 4),
                          login_calls_share=round(nlogin / ncalls, 4), calls_with_token_share=round(ntok / ncalls, 4))

    # (3) 同じ場面の別の用事が、同じ読みをくり返す割合
    sc = defaultdict(list)
    for t, v in C.items():
        sc[t.split("_")[0]].append(t)
    reads = rep = rep_same = 0
    for s, ts in sc.items():
        if len(ts) < 2:
            continue
        keyset = {}
        for t in ts:
            keyset[t] = {}
            for c in C[t]["calls"]:
                if c["m"] != "GET" or c["op"].split(".")[1] in LOGIN:
                    continue
                k = (c["op"], norm({kk: vv for kk, vv in c["args"].items() if kk != "access_token"}))
                keyset[t].setdefault(k, c["resp"])
        for t in ts:
            for c in C[t]["calls"]:
                if c["m"] != "GET" or c["op"].split(".")[1] in LOGIN:
                    continue
                k = (c["op"], norm({kk: vv for kk, vv in c["args"].items() if kk != "access_token"}))
                reads += 1
                others = [keyset[u][k] for u in ts if u != t and k in keyset[u]]
                if others:
                    rep += 1
                    rep_same += any(o == c["resp"] for o in others)
    res["Q3"] = dict(scenarios=sum(1 for ts in sc.values() if len(ts) >= 2), reads=reads,
                     repeated_in_sibling=round(rep / reads, 4), repeated_same_response=round(rep_same / reads, 4))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
