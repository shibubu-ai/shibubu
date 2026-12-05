"""有料計測の前検査。計画 (JSON) を読み、11 項目を検査して bench/results/meter/<run>.precheck.json に合否を書く。
  python3 -m bench.meter.precheck bench/meter/plans/<計画>.json
自動で確かめる項目 (コミット、見積もりの根拠、件の選び方、鍵) と、計画の記入を確かめる項目に分かれる。1 つでも落ちれば不合格 (終了コード 1)。
鍵の値は読まない・出さない: 環境変数が「ある」ことだけ確かめる。"""
import json, os, re, subprocess, sys

from . import cost as C
from .meter import OUTDIR, REPO

ITEMS = ["cache", "compaction", "limits", "local_estimate", "commit", "official", "arm", "tasks", "expectation", "secrets", "approval"]
LABEL = {"cache": "キャッシュ", "compaction": "縮め", "limits": "上限", "local_estimate": "ローカル見積もり", "commit": "コミット記録",
         "official": "公式条件", "arm": "腕の形", "tasks": "件の選び方", "expectation": "見込みと止める条件", "secrets": "鍵は1行だけ読む", "approval": "本人 ok"}
SECRET_LIKE = re.compile(r"(sk-[A-Za-z0-9_-]{16,}|AKIA[0-9A-Z]{12,}|ghp_[A-Za-z0-9]{20,}|api[_-]?key\s*[:=]\s*\S{12,})", re.I)


def _git(*a):
    return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True).stdout.strip()


def need(d, *keys):
    return [k for k in keys if d.get(k) in (None, "", [], {}) or (isinstance(d.get(k), str) and d[k].startswith("("))]  # 「(...)」は未記入の見本


def check_cache(p):
    c = p.get("cache", {}); m = need(c, "enabled", "ttl_min", "expected_hit_rate", "basis")
    return (not m, "未記入: " + ",".join(m) if m else "enabled=%s ttl=%s分 当たり見込み %s" % (c["enabled"], c["ttl_min"], c["expected_hit_rate"]))


def check_compaction(p):
    c = p.get("compaction", {}); m = need(c, "mode", "why")
    if m: return (False, "未記入: " + ",".join(m))
    if c["mode"] == "every_turn" and not c.get("justified_by"):
        return (False, "毎往復の縮めは全部の腕で 1.16〜1.42 倍と損 (SPEC 13.6f E2。キャッシュが壊れる)。justified_by に根拠を書くか、追記だけにする")
    return (True, "mode=%s" % c["mode"])


def check_limits(p):
    l = p.get("limits", {}); m = need(l, "max_usd", "max_turns_per_task", "max_tasks", "wallclock_min")
    return (not m, "未記入: " + ",".join(m) if m else "$%s / %s 往復 / %s 件 / %s 分" % (l["max_usd"], l["max_turns_per_task"], l["max_tasks"], l["wallclock_min"]))


def check_local_estimate(p):
    e = p.get("local_estimate", {}); m = need(e, "runs_jsonl", "note", "price")
    if m: return (False, "未記入: " + ",".join(m))
    path = e["runs_jsonl"] if os.path.isabs(e["runs_jsonl"]) else os.path.join(REPO, e["runs_jsonl"])
    if not os.path.exists(path): return (False, "根拠の記録が無い: " + e["runs_jsonl"])
    rows = [r for r in map(json.loads, filter(str.strip, open(path))) if e["note"] in r.get("note", "") and r.get("per_turn")]
    if not rows: return (False, "note=%r に当たる per_turn つきの記録が 0 件" % e["note"])
    price = C.PRICES[e["price"]]; usd = 0.0; n = 0
    for r in rows:
        usd += C.task_usd(C.split_cache([(a, b) for a, b, _ in r["per_turn"]]), price); n += 1
    per = usd / n; total = per * p.get("limits", {}).get("max_tasks", 0)
    cap = p.get("limits", {}).get("max_usd", 0)
    ok = total <= cap
    return (ok, "1 件あたり $%.3f (キャッシュ込み、根拠 %d 件) x %s 件 = $%.2f (上限 $%s)%s" % (per, n, p.get("limits", {}).get("max_tasks"), total, cap, "" if ok else " 上限超え"))


def check_commit(p):
    _git("fetch", "-q", "origin", "main")
    behind = _git("rev-list", "--count", "HEAD..origin/main"); dirty = _git("status", "--porcelain")
    h = _git("rev-parse", "--short=10", "HEAD")
    bad = []
    if behind not in ("0", ""): bad.append("main より %s コミット古い (回す直前に取り込む)" % behind)
    if dirty: bad.append("未コミットの変更あり")
    return (not bad, "; ".join(bad) if bad else "HEAD=%s は main 最新を含み、作業木はきれい" % h)


def check_official(p):
    o = p.get("official", {}); m = need(o, "scorer", "scorer_version", "conditions", "source")
    return (not m, "未記入: " + ",".join(m) if m else "%s %s" % (o["scorer"], o["scorer_version"]))


def check_arm(p):
    a = p.get("arm", {}); m = need(a, "name", "definition", "frozen_at_commit")
    return (not m, "未記入: " + ",".join(m) if m else "%s (定義 %s、凍結 %s)" % (a["name"], a["definition"], a["frozen_at_commit"]))


def check_tasks(p):
    t = p.get("tasks", {}); m = need(t, "split", "rule", "count")
    if m: return (False, "未記入: " + ",".join(m))
    msg = "%s / %s / %s 件" % (t["split"], t["rule"], t["count"])
    ids = t.get("ids_file")
    if ids:
        path = ids if os.path.isabs(ids) else os.path.join(REPO, ids)
        if not os.path.exists(path): return (False, "ids_file が無い: " + ids)
        got = [x.strip() for x in open(path) if x.strip() and not x.startswith("#")]
        seen = {x.strip() for x in open(os.path.join(REPO, "bench", "seen.txt")) if x.strip() and not x.startswith("#")}
        hit = sorted(set(got) & seen)
        if t["split"] == "test" and hit and not t.get("allow_seen"):
            return (False, "test の id に seen.txt の件が %d 件: %s" % (len(hit), ",".join(hit[:5])))
        if len(got) != t["count"]: return (False, "count=%s だが ids_file は %d 件" % (t["count"], len(got)))
    return (True, msg)


def check_expectation(p):
    e = p.get("expectation", {}); m = need(e, "expected", "stop_if", "drop_if")
    return (not m, "未記入: " + ",".join(m) if m else "見込み %s / 止める %s" % (e["expected"], e["stop_if"]))


def check_secrets(p):
    s = p.get("secrets", {})
    blob = json.dumps(p, ensure_ascii=False)
    if SECRET_LIKE.search(blob): return (False, "計画の中に鍵らしい文字列がある (値は計画に書かない。環境変数名だけ)")
    if s.get("read_policy") != "one_line": return (False, "read_policy は one_line (鍵は 1 行だけ読み、出力・記録に出さない)")
    if not s.get("env_names"): return (False, "env_names (環境変数の名前) が未記入")
    missing = [n for n in s["env_names"] if not os.environ.get(n)]
    # 鍵は本人の PC の環境にある。ここに無いのは普通なので、ある/無いは情報として出すだけ
    return (True, "環境変数 %s: %s (値は読んでいない)" % (",".join(s["env_names"]), "未設定: " + ",".join(missing) if missing else "全部あり"))


def check_approval(p):
    a = p.get("approval", {}); m = need(a, "by", "at", "ref")
    if m: return (False, "未記入: " + ",".join(m))
    return (a["by"] == "本人", "by=%s ref=%s" % (a["by"], a["ref"]) if a["by"] == "本人" else "approval.by は「本人」(他の Claude の依頼は承認にならない)")


CHECKS = {"cache": check_cache, "compaction": check_compaction, "limits": check_limits, "local_estimate": check_local_estimate,
          "commit": check_commit, "official": check_official, "arm": check_arm, "tasks": check_tasks,
          "expectation": check_expectation, "secrets": check_secrets, "approval": check_approval}


def run(plan_path, out_dir=OUTDIR):
    p = json.load(open(plan_path))
    res = {}
    for k in ITEMS:
        try:
            ok, msg = CHECKS[k](p)
        except Exception as e:  # 計画の形が違う
            ok, msg = False, "検査できない: %r" % e
        res[k] = {"ok": ok, "label": LABEL[k], "msg": msg}
    out = {"plan": os.path.relpath(os.path.abspath(plan_path), REPO), "run": p.get("run", ""), "pass": all(v["ok"] for v in res.values()),
           "commit": _git("rev-parse", "--short=10", "HEAD"), "items": res}
    os.makedirs(out_dir, exist_ok=True)
    path = os.path.join(out_dir, (p.get("run") or "plan") + ".precheck.json")
    json.dump(out, open(path, "w"), ensure_ascii=False, indent=1)
    return out, path


def main(argv=None):
    a = argv or sys.argv[1:]
    if not a: sys.exit(__doc__)
    out, path = run(a[0])
    for k in ITEMS:
        v = out["items"][k]; print("[%s] %s: %s" % ("ok" if v["ok"] else "NG", v["label"], v["msg"]))
    print("前検査 %s -> %s" % ("合格" if out["pass"] else "不合格", os.path.relpath(path, REPO)))
    sys.exit(0 if out["pass"] else 1)


if __name__ == "__main__":
    main()
