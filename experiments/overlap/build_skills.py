"""W5 の腕で使う手順の倉庫を作る (SPEC 12.11)。どれも作り方を条件として記録に残す。

  --kind x8   1 文の手引き。元の用事のお手本の解が呼んだ API の並びを、機械的に 1 行にする
              (「spotify.login → spotify.show_song_library (全ページ) → …」)。値は入れない。
  --kind gt   場面ごとの関数 (分岐つき)。元の用事のお手本の解そのものを、場面の引数を受け取る関数にする。
              AppWorld の解はもともと場面の変形をまとめて分岐で書いてあるので、12.11 の「まとめて分岐を
              持たせた技」の上限にあたる (正しい手順を OS が持っているとき、4B が名前で呼べるか)。
              人が書いた解なので、モデルが書いた手順をためる現実の形ではない。
  --kind ep   初めての用事のための、場面によらない部品。train のお手本の解が使った API のうち、
              ページ送りがあるものを「全ページ取る」関数にし、アプリごとにログインして鍵を返す関数を足す。
              中身は決まりきった型で、用事の解は入れない。

出力は 1 行 1 手順の JSONL (task、apps、text、signature、doc、code)。数字と API 名だけで、用事の文面は入れない。
"""
import argparse
import json
import re

from appworld import load_task_ids
from appworld.requester import _get_api_name_to_doc
from appworld.task import Task

_PATHS = {}


def api_name(app, method, url):
    if app not in _PATHS:
        _PATHS[app] = [(d["method"].lower(), re.compile("^" + re.sub(r"\{\w+\}", r"[^/]+", d["path"]) + "$"), n)
                       for n, d in _get_api_name_to_doc(app, include_private_apis=True).items()]
    for m, rx, n in _PATHS[app]:
        if m == method and rx.match(url):
            return n
    return url


def steps(tid):
    t = Task.load(task_id=tid, load_ground_truth=True, ground_truth_mode="full")
    out = []
    for c in t.ground_truth.api_calls or []:
        app = c["url"].strip("/").split("/")[0]
        n = "%s.%s" % (app, api_name(app, c["method"], c["url"]))
        pg = "page_index" in (c.get("data") or {})
        if out and out[-1][0] == n:
            out[-1][1] = out[-1][1] or pg
            out[-1][2] += 1
            continue
        out.append([n, pg, 1])
    return t, out


def x8(tid):
    t, st = steps(tid)
    parts = []
    for n, pg, k in st:
        if n.startswith("api_docs."):
            continue
        parts.append(n + (" (all pages)" if pg else (" (×%d)" % k if k > 2 else "")))
    return dict(task=tid, apps=t.ground_truth.required_apps, text=" → ".join(parts))


def gt(tid):
    t = Task.load(task_id=tid, load_ground_truth=True, ground_truth_mode="full")
    scen = tid.split("_")[0]
    src = t.ground_truth.solution_code
    src = re.sub(r"\bdef _solution\(", "def _gt_%s(" % scen, src)
    src = re.sub(r"\bdef solution\(", "def _gt_full_%s(" % scen, src)
    keys = sorted(t.ground_truth.public_data)
    sig = "solve_%s(%s)" % (scen, ", ".join(keys))
    doc = "Does the whole task for this kind of request (%s) and returns the answer (None if the task has no answer). Then call apis.supervisor.complete_task(answer=...)." % (
        ", ".join(t.ground_truth.required_apps))
    wrapper = ("def %s:\n    \"\"\"%s\"\"\"\n    from munch import Munch as _M\n"
               "    from appworld.apps.admin.models import MainUserMunch as _U\n"
               "    _p = apis.supervisor.show_profile()\n"
               "    _p['account_passwords'] = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\n"
               "    return _gt_%s(_U(_M(_p)), _GtApis(apis), requester, _M(%s))\n") % (
        sig, doc, scen, "{" + ", ".join("%r: %s" % (k, k) for k in keys) + "}")
    return dict(task=tid, apps=t.ground_truth.required_apps, signature=sig, doc=doc,
                code=src + "\n\n" + GT_PROXY + "\n\n" + wrapper, name="solve_" + scen)


# お手本の解は、応答が Munch で日時が日時型になっている前提で書かれている。モデルの REPL の設定は
# 変えずに、解の中だけそう見えるように包む。
GT_PROXY = """
class _GtApis:
    def __init__(self, apis):
        self._apis = apis
    def __getattr__(self, app):
        real = getattr(self._apis, app)
        class _A:
            def __getattr__(_s, api):
                f = getattr(real, api)
                if api == "access_token_from":
                    return f
                def g(*a, **k):
                    from munch import munchify
                    from appworld.requester import _parse_datetimes
                    return munchify(_parse_datetimes(f(*a, **k)))
                return g
        return _A()
"""


def ep(split):
    seen, out = set(), []
    for tid in load_task_ids(split):
        _, st = steps(tid)
        for n, pg, _k in st:
            app, api = n.split(".", 1)
            if app in ("api_docs", "supervisor") or not pg or n in seen:
                continue
            seen.add(n)
            params = [q["name"] for q in _get_api_name_to_doc(app, include_private_apis=True)[api]["parameters"]
                      if q["name"] not in ("page_index", "page_limit")]
            fn = "all_%s_%s" % (app, api)
            code = ("def %s(**kwargs):\n    \"\"\"Calls apis.%s.%s over all pages and returns one list.\"\"\"\n"
                    "    out, page = [], 0\n    while True:\n"
                    "        r = apis.%s.%s(page_index=page, **kwargs)\n"
                    "        if not r:\n            return out\n        out += r\n        page += 1\n") % (fn, app, api, app, api)
            out.append(dict(task="ep", apps=[app], signature="%s(%s)" % (fn, ", ".join(params)),
                            doc="all pages of apis.%s.%s, as one list" % (app, api), code=code, name=fn))
    for app in sorted({o["apps"][0] for o in out}):
        fn = "token_%s" % app
        code = ("def %s():\n    \"\"\"Logs in to %s with the password from the supervisor app and returns the access_token.\"\"\"\n"
                "    pw = {a['account_name']: a['password'] for a in apis.supervisor.show_account_passwords()}\n"
                "    prof = apis.supervisor.show_profile()\n"
                "    user = prof['phone_number'] if %r == 'phone' else prof['email']\n"
                "    return apis.%s.login(username=user, password=pw[%r])['access_token']\n") % (fn, app, app, app, app)
        out.append(dict(task="ep", apps=[app], signature=fn + "()", doc="access_token for %s" % app, code=code, name=fn))
    return out


Z2_RUNTIME = """
def _z2_ids(item, p):
    if not isinstance(item, dict):
        return []
    if p in item:
        return [item[p]]
    if p + "s" in item and isinstance(item[p + "s"], list):
        return list(item[p + "s"])
    lst = item.get(p[:-3] + "s") if p.endswith("_id") else None
    if isinstance(lst, list):
        return [x.get("id", x.get(p)) for x in lst if isinstance(x, dict)]
    return []

def _z2_all(f, **kw):
    out, i = [], 0
    while i < 200:
        r = f(page_index=i, **kw)
        if not isinstance(r, list):
            return r if i == 0 else out
        if not r:
            return out
        out += r
        i += 1
    return out
"""


def z2(split, exclude, top):
    """Z2: train のお手本の解でよく出る「一覧 (全ページ) → 詳しく見る」の並びを、穴のある大きな操作にする。
    読むだけ (GET) の並びだけ。値の受け渡しは「次の API の引数 x_id を、前の結果の x_id / x_ids / xs[].id から取る」
    という決まった規則だけで、用事ごとの決め打ちはしない。"""
    import collections
    cnt = collections.Counter()
    for tid in load_task_ids(split):
        if tid.split("_")[0] in exclude:
            continue
        _, st = steps(tid)
        seq = [(n, pg) for n, pg, k in st if not n.startswith(("api_docs.", "supervisor.")) and not n.endswith(".login")]
        seen = set()
        for n in (2, 3):
            for i in range(len(seq) - n + 1):
                g = tuple(seq[i:i + n])
                if len({x[0] for x in g}) == n and g not in seen:
                    seen.add(g)
                    cnt[g] += 1
    out = []
    for g, c in cnt.most_common():
        if len(out) >= top:
            break
        apps = {x[0].split(".")[0] for x in g}
        docs = []
        ok = g[0][1]  # 最初は一覧 (ページあり) から始まる並びだけ
        for n, pg in g:
            app, api = n.split(".", 1)
            d = _get_api_name_to_doc(app, include_private_apis=True).get(api)
            if not d or d["method"].lower() != "get":
                ok = False
                break
            docs.append((app, api, [q["name"] for q in d["parameters"]]))
        if not ok:
            continue
        holes = []  # 2 つ目以降の API が受け取る x_id
        for app, api, ps in docs[1:]:
            ids = [q for q in ps if q.endswith("_id")]
            if not ids:
                ok = False
                break
            holes.append(ids[0])
        if not ok:
            continue
        name = "z2_" + "__".join(api for _, api, _ in docs)
        a0, api0, ps0 = docs[0]
        kw0 = [q for q in ps0 if q not in ("page_index", "page_limit")]
        body = ["def %s(**kwargs):" % name,
                "    \"\"\"%s. Returns the final results as one list.\"\"\"" % " then ".join("%s.%s" % (x, y) for x, y, _ in docs),
                "    tok = kwargs.get('access_token')",
                "    cur = _z2_all(apis.%s.%s, **kwargs)" % (a0, api0)]
        for (app, api, ps), hole in zip(docs[1:], holes):
            extra = ", access_token=tok" if "access_token" in ps else ""
            body += ["    nxt = []",
                     "    for it in (cur if isinstance(cur, list) else [cur]):",
                     "        for v in _z2_ids(it, %r):" % hole,
                     "            nxt.append(apis.%s.%s(%s=v%s))" % (app, api, hole, extra),
                     "    cur = nxt"]
        body.append("    return cur")
        out.append(dict(task="z2", count=c, apps=sorted(apps), name=name,
                        signature="%s(%s)" % (name, ", ".join(kw0)),
                        doc="all pages of %s.%s, then %s for each item" % (a0, api0, ", then ".join("%s.%s" % (x, y) for x, y, _ in docs[1:])),
                        code=Z2_RUNTIME + "\n" + "\n".join(body)))
    return out


def u3(targets):
    """U3: 用事ごとに、別の場面の train の用事のお手本の解を 1 本、手本として選ぶ。
    選び方: 前置きを除いた API の集合の重なり (Jaccard) が一番大きいもの。同じ場面は除く。
    相手の用事の API の集合は、その用事のお手本の解から取る (評価の用事が train のときだけ使える。dev では使わない)。"""
    def apiset(tid):
        _, st = steps(tid)
        return {n for n, _, _ in st if not n.startswith(("api_docs.", "supervisor.")) and not n.endswith(".login")}
    pool = {t: apiset(t) for t in load_task_ids("train")}
    out = []
    for tgt in targets:
        if tgt not in pool:
            raise SystemExit("u3 の相手は train の用事だけ: " + tgt)
        A = pool[tgt]
        cands = [(len(A & B) / max(1, len(A | B)), t) for t, B in pool.items() if t.split("_")[0] != tgt.split("_")[0]]
        score, best = max(cands, key=lambda x: (x[0], -ord(x[1][0])))
        code = Task.load(task_id=best, load_ground_truth=True, ground_truth_mode="full").ground_truth.solution_code
        out.append(dict(task=best, **{"for": tgt}, jaccard=round(score, 3), code=code))
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--kind", required=True, choices=["x8", "gt", "ep", "gtsrc", "z2", "u3"])
    p.add_argument("--targets", nargs="*", default=[], help="u3: 手本を選ぶ相手の用事")
    p.add_argument("--exclude-scenarios", nargs="*", default=[], help="z2: 並びを数えるときに除く場面 (評価に使う場面)")
    p.add_argument("--top", type=int, default=20)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--split", default="train")
    p.add_argument("--out", required=True)
    a = p.parse_args()
    allowed = set(load_task_ids("train")) | set(load_task_ids("dev"))
    for i in a.ids or []:
        if i not in allowed:
            raise SystemExit("train と dev 以外から手順を作らない: " + i)
    if a.kind == "ep" and a.split not in ("train", "dev"):
        raise SystemExit("train と dev 以外から手順を作らない")
    if a.kind == "u3":
        rows = u3(a.targets)
    elif a.kind == "z2":
        rows = z2(a.split, set(a.exclude_scenarios), a.top)
    elif a.kind == "gtsrc":  # U2: お手本の解のコードをそのまま見せる (学習ありの側の上限)
        rows = [dict(task=i, code=Task.load(task_id=i, load_ground_truth=True, ground_truth_mode="full").ground_truth.solution_code)
                for i in a.ids]
    else:
        rows = ep(a.split) if a.kind == "ep" else [(x8 if a.kind == "x8" else gt)(i) for i in a.ids]
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    print(a.kind, len(rows))


if __name__ == "__main__":
    main()
