"""runner 8: 落ちた用事の「手順の組み立て」を、お手本の API の並びと比べて数える (モデルなし、spec 2 の頼み、inv30 の q0.py に合わせた形)。
用事の文面や返事の中身は出さない。数と型と id だけ (AppWorld の決まり 1)。
  cd ~/w/appworld && . venv/bin/activate && python -I assembly.py <出力 json> <腕名=state_dir=実験名> ...
各落ちた用事について:
  (a) お手本の API (アプリ + API 名。api_docs と supervisor、ログインは除く) の並びに対する、モデルが呼んだ API の並び:
      欠け (お手本にあってモデルが一度も呼ばない)、余り (モデルだけが呼んだ)、順の違い (共通の API の初出の順の逆転の数)
  (b) 欠けた API が、モデルの見た「API の一覧」(show_api_descriptions の出力) に出ていたか:
      listed = そのアプリの一覧を読み、その中に名前があった / app_not_listed = そのアプリの一覧を一度も読んでいない
"""
import glob, json, os, re, sys
DATA = os.path.expanduser("~/w/appworld/data")
SKIP_APPS = {"api_docs"}


def load_specs():
    specs = []
    for p in glob.glob(os.path.join(DATA, "api_docs", "standard", "*.json")):
        app = os.path.basename(p)[:-5]
        if app == "api_docs":
            continue
        for name, d in json.load(open(p)).items():
            rx = re.compile("^" + re.sub(r"\{[^}]+\}", "[^/]+", d["path"]) + "$")
            specs.append((d["method"].lower(), rx, app, name))
    return specs


SPECS = load_specs()


def api_of(c):
    u = c["url"].split("?")[0]
    for m, rx, app, name in SPECS:
        if m == c["method"].lower() and rx.match(u):
            return (app, name)
    return None


def relevant(a):
    return a and a[0] not in SKIP_APPS and not (a[0] == "supervisor") and a[1] not in ("login", "logout")


def seq(calls):
    out = []
    for c in calls:
        a = api_of(c)
        if relevant(a):
            out.append(a)
    return out


def firsts(s):
    o = []
    for a in s:
        if a not in o:
            o.append(a)
    return o


def listed_apps(md):
    """環境の記録から、show_api_descriptions を読んだアプリと、その一覧の API 名。"""
    res = {}
    for blk in md.split("### Environment Interaction")[1:]:
        m = re.search(r"show_api_descriptions\(app_name=['\"](\w+)['\"]\)", blk)
        if m:
            res.setdefault(m.group(1), set()).update(re.findall(r'"name": "(\w+)"', blk))
    return res


def main():
    out, rows = sys.argv[1], []
    for spec in sys.argv[2:]:
        arm, state, exp = spec.split("=")
        for rp in sorted(glob.glob(os.path.join(os.path.expanduser(state), "tasks", "*", "result.json"))):
            r = json.load(open(rp)); tid = r["id"]
            if r["finished"]:
                continue
            td = os.path.join(os.path.expanduser("~/w/appworld/experiments/outputs"), exp, "tasks", tid)
            logp = os.path.join(td, "logs", "api_calls.jsonl")
            if not os.path.exists(logp):
                continue
            mcalls = [json.loads(l) for l in open(logp) if l.strip()]
            gcalls = json.load(open(os.path.join(DATA, "tasks", tid, "ground_truth", "api_calls.json")))
            ms, gs = seq(mcalls), seq(gcalls)
            mf, gf = firsts(ms), firsts(gs)
            missing = [a for a in gf if a not in mf]
            extra = [a for a in mf if a not in gf]
            common_g = [a for a in gf if a in mf]
            common_m = [a for a in mf if a in gf]
            pos = {a: i for i, a in enumerate(common_g)}
            inv = sum(1 for i in range(len(common_m)) for j in range(i + 1, len(common_m)) if pos[common_m[i]] > pos[common_m[j]])
            md = open(os.path.join(td, "logs", "environment_io.md")).read() if os.path.exists(os.path.join(td, "logs", "environment_io.md")) else ""
            la = listed_apps(md)
            kinds = {}
            for a in missing:
                if a[0] not in la:
                    kinds[a[0] + "." + a[1]] = "app_not_listed"
                else:
                    kinds[a[0] + "." + a[1]] = "listed" if a[1] in la[a[0]] else "not_in_list"
            rows.append(dict(arm=arm, id=tid, tests=r["tests_passed"], stop=r["stop"], oracle_apis=len(gf), model_apis=len(mf),
                             missing=len(missing), extra=len(extra), order_inversions=inv,
                             missing_listed=sum(v == "listed" for v in kinds.values()),
                             missing_app_not_listed=sum(v == "app_not_listed" for v in kinds.values()),
                             missing_detail=kinds, extra_apis=[a[0] + "." + a[1] for a in extra]))
    json.dump(rows, open(out, "w"), ensure_ascii=False, indent=1)
    print(len(rows), "rows")
    for r in rows:
        print(r["arm"], r["id"], r["tests"], r["stop"], "oracle", r["oracle_apis"], "model", r["model_apis"], "missing", r["missing"],
              "(listed %d, app_not_listed %d)" % (r["missing_listed"], r["missing_app_not_listed"]), "extra", r["extra"], "inv", r["order_inversions"])


main()
