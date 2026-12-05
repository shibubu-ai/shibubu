"""AppWorld の落ちた用事を、層で取れる型か、モデルが要る側の候補かに機械的に分ける (spec 2 の問い、2026-12-01)。
文面は出さない。出すのは用事の id、難しさ (metadata.json の difficulty)、落ちた確かめの型の数、分けた型だけ。

分け方 (上から順に最初に当たったもの):
  答えの形     落ちた確かめが全部「答え」(answers match) で、通った確かめが 1 つ以上 (状態は通って答えだけ落ちた)
  くり返し上限 往復の上限で止まり、同じ API 呼び出し (道とデータが同じ) を 3 回以上くり返した
  書き込み0    終わったと申し出たのに、書き込み (get 以外、ログインを除く) が 0 回で、答え以外の確かめが落ちた
  読み残し     モデルがめくった一覧で、最後に読んだページの次にまだ行があった (始まりの状態の世界で次のページを 1 回呼んで確かめる。
               AppWorld の venv の python で回す。--no-replay なら数えない)
  一覧の引数の値違い (spec の 5 型の外に足した) お手本がめくった一覧の道を呼んだが、ページ以外の引数がお手本と一致しない
               (例: 前の出力にある値と違う綴り。前の出力から値を写す層 (W2) で取れる候補)
  どれでもない 上のどれでもない (= モデルの賢さが要る側の候補)

  ~/w/appworld/venv/bin/python bench/aw_fail_class.py APPWORLD_DIR OUTPUTS_DIR/<実験> RUN.aw.jsonl
"""
import json, os, re, sys
from collections import Counter



def kind(first):
    f = first.lower()
    if "answers match" in f: return "答え"
    if "model changes match" in f or "no model changes" in f or "added or removed" in f: return "余計な変更"
    if "exactly" in f: return "変更の数"
    if any(w in f for w in ("match", "equal", "content", "same")): return "中身の値"
    return "ほか"


def report(path):
    txt = open(path).read()
    fails = txt.split("─ Fails ─")[-1] if "─ Fails ─" in txt else ""
    firsts = [m.group(1) for m in re.finditer(r">> Failed Requirement\n(.+)", fails)]
    passed = len(re.findall(r">> Passed Requirement", txt))
    return Counter(kind(f) for f in firsts), passed


def load_calls(path):
    out = []
    for l in open(path) if os.path.exists(path) else []:
        try:
            c = json.loads(l)
        except Exception:
            continue
        d = c.get("data")
        if isinstance(d, str):
            try: d = json.loads(d)
            except Exception: d = {}
        out.append((c.get("method", "").lower(), c.get("url", ""), d or {}))
    return out


SKIP = {"access_token", "page_index", "page_limit"}


def page_groups(calls):
    """ページのある一覧の呼び出しを (道, ページ以外の引数) ごとにまとめ、読んだ行数の上限を返す。page_limit の既定は 5。"""
    m = {}
    for meth, url, d in calls:
        if meth == "get" and "page_index" in d:
            key = (url, json.dumps({k: v for k, v in d.items() if k not in SKIP}, sort_keys=True))
            try: rows = (int(d["page_index"]) + 1) * int(d.get("page_limit", 5))
            except Exception: continue
            m[key] = max(m.get(key, 0), rows)
    return m


def page_check(calls, gt):
    """お手本がめくった一覧ごとに: モデルがその道を呼んだのに引数が一致しない -> 値違い、一致したが読んだ行が少ない -> 読み残し。
    お手本の最後のページは空のページとみなす (お手本は空が返るまでめくる)。"""
    mg, gg = page_groups(calls), page_groups(gt)
    murls = {u for m, u, _ in calls if m == "get"}
    wrong, short = 0, 0
    for (u, a), grows in gg.items():
        need = grows - 5  # 最後の空のページの分を引く (page_limit 5 として)
        ga = json.loads(a)
        # 一致 = 両方にある引数の値がすべて同じ (お手本だけが渡す余分な引数、例えば空でない query は見ない)
        got = [r for (mu, ma), r in mg.items() if mu == u and all(ga[k] == v for k, v in json.loads(ma).items() if k in ga)]
        if got:
            if max(got) < need: short += 1
        elif u in murls:
            wrong += 1
    return wrong, short


def api_map(aw):
    """(method, 道の正規表現) -> (アプリ, API 名, 道の引数名)。"""
    out = []
    d = os.path.join(aw, "data", "api_docs", "standard")
    for f in os.listdir(d):
        if f == "api_docs.json": continue
        for name, v in json.load(open(os.path.join(d, f))).items():
            names = re.findall(r"{(\w+)}", v["path"])
            rx = re.compile("^" + re.sub(r"{\w+}", "([^/]+)", v["path"]) + "$")
            out.append((v["method"].lower(), rx, v["app_name"], name, names))
    return out


def unread_more(aw, tid, calls, amap):
    """モデルがめくった一覧ごとに、最後に読んだページの次を、始まりの状態の世界で 1 回だけ呼んで、まだ行があったかを見る。
    行があった一覧の数を返す (読み残し)。読むだけの呼び出しで、モデルの回の記録や採点には触らない。"""
    last = {}
    for meth, url, d in calls:
        if meth == "get" and "page_index" in d:
            key = (url, json.dumps({k: v for k, v in d.items() if k != "page_index"}, sort_keys=True))
            try: last[key] = max(last.get(key, -1), int(d["page_index"]))
            except Exception: pass
    if not last: return 0
    from appworld import AppWorld
    n = 0
    with AppWorld(task_id=tid, experiment_name="_r5_replay_" + tid) as w:
        for (url, a), k in last.items():
            args = json.loads(a)
            for meth, rx, app, name, names in amap:
                m = rx.match(url)
                if meth == "get" and m:
                    args.update(dict(zip(names, m.groups())))
                    code = "print('MURLEN', len(apis.%s.%s(**%r, page_index=%d)))" % (app, name, args, k + 1)
                    out = w.execute(code)
                    mm = re.search(r"MURLEN (\d+)", out or "")
                    if mm and int(mm.group(1)) > 0: n += 1
                    break
    import shutil
    shutil.rmtree(os.path.join("experiments", "outputs", "_r5_replay_" + tid), ignore_errors=True)
    return n


def main():
    global AMAP, REPLAY
    aw, outdir, runf = sys.argv[1:4]
    REPLAY = "--no-replay" not in sys.argv
    AMAP = api_map(aw)
    total = Counter()
    for l in open(runf):
        r = json.loads(l)
        tid = r["id"]
        meta = json.load(open(os.path.join(aw, "data", "tasks", tid, "ground_truth", "metadata.json")))
        row = {"id": tid, "difficulty": meta.get("difficulty"), "finished": r["finished"]}
        if r["finished"]:
            row["class"] = "通った"
        else:
            tdir = os.path.join(outdir, "tasks", tid)
            fk, passed = report(os.path.join(tdir, "evaluation", "report.md"))
            calls = load_calls(os.path.join(tdir, "logs", "api_calls.jsonl"))
            gt = load_calls(os.path.join(aw, "data", "tasks", tid, "ground_truth", "api_calls.json"))
            if not gt:  # api_calls.json は 1 つの JSON の配列
                try:
                    gt = [(c.get("method", "").lower(), c.get("url", ""), json.loads(c["data"]) if isinstance(c.get("data"), str) else (c.get("data") or {}))
                          for c in json.load(open(os.path.join(aw, "data", "tasks", tid, "ground_truth", "api_calls.json")))]
                except Exception:
                    gt = []
            writes = sum(1 for m, u, _ in calls if m != "get" and "/auth/" not in u)
            rep = Counter((m, u, json.dumps(d, sort_keys=True)) for m, u, d in calls)
            maxrep = max(rep.values()) if rep else 0
            wrong, _ = page_check(calls, gt)
            short = unread_more(aw, tid, calls, AMAP) if REPLAY else 0
            if fk and set(fk) == {"答え"} and passed > 0:
                c = "答えの形"
            elif r.get("stop") not in ("complete_task",) and maxrep >= 3:
                c = "くり返し上限"
            elif r.get("called_complete") and writes == 0 and set(fk) - {"答え"}:
                c = "書き込み0"
            elif short:
                c = "読み残し"
            elif wrong:
                c = "一覧の引数の値違い"
            else:
                c = "どれでもない"
            row.update({"class": c, "fails": dict(fk), "passed": passed, "writes": writes, "max_repeat": maxrep,
                        "pages_short": short, "page_args_wrong": wrong, "stop": r.get("stop"), "called_complete": r.get("called_complete")})
        total[row["class"]] += 1
        print(json.dumps(row, ensure_ascii=False))
    print(json.dumps({"id": "合計", **total}, ensure_ascii=False))


if __name__ == "__main__":
    main()
