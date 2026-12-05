"""AppWorld の落ちた用事を、層で取れる型かモデルが要る型かに分ける (spec 2 の問い、2026-12-01)。文面は出さず数と型だけ。

  python3 bench/aw_fail_class.py <appworld_run の --out (.aw.jsonl)> <OUTPUTS_DIR/<実験>> [--data ~/w/appworld/data]

落ちた用事ごとに: 難しさ (ground_truth/metadata.json の difficulty 1〜3)、落ちた確かめの型 (aw_fail_types.py と同じ言い回しの型)、
次の型の 1 つ (上から順に当てる。決まりは結果を見る前に書いた):
  答えの形       落ちた確かめが全部「答え」(状態の確かめは全部通って、答えだけ落ちた)
  書き込み0の申し出 complete_task を呼んだが、それより前に成功の見込みがある書き込み (GET 以外。ログイン、api_docs、complete_task を除く) が 0 回
  くり返しで上限  complete_task を呼ばずに往復の上限で止まり、同じ (method, url, data) の呼び出しが 5 回以上ある
  読み残し       お手本の解が page_index を k ページまでめくった一覧の道具 (同じ url) を、モデルは k ページ未満しか読んでいない
  どれでもない    上のどれでもない (= モデルが要る側の候補)
お手本の解の呼び出し (ground_truth/api_calls.json) は分類にだけ使い、腕の調整には使わない。
"""
import argparse, json, os, re, sys
from collections import Counter

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))


def kind(first):
    f = first.lower()
    if "answers match" in f: return "答え"
    if "model changes match" in f or "no model changes" in f or "added or removed" in f: return "余計な変更"
    if "exactly" in f: return "変更の数"
    if any(w in f for w in ("match", "equal", "content", "same")): return "中身の値"
    return "ほか"


def fail_kinds(task_dir):
    p = os.path.join(task_dir, "evaluation", "report.md")
    if not os.path.exists(p):
        return None
    txt = open(p).read()
    fails = txt.split("─ Fails ─")[-1] if "─ Fails ─" in txt else ""
    return Counter(kind(m.group(1)) for m in re.finditer(r">> Failed Requirement\n(.+)", fails))


def is_write(c):
    u = c["url"]
    return (c["method"].lower() != "get" and not u.startswith("/api_docs") and "/auth/" not in u
            and not u.endswith("/complete_task"))


def pages(calls):
    """url ごとに読んだページ数 (page_index の最大 + 1)。page_index を付けない呼び出しは 1 ページ。"""
    out = {}
    for c in calls:
        if c["method"].lower() != "get" or c["url"].startswith("/api_docs"):
            continue
        d = c.get("data") or {}
        if "page_index" in d or c["url"] in out:
            pi = d.get("page_index", 0)
            try:
                pi = int(pi)
            except Exception:
                pi = 0
            out[c["url"]] = max(out.get(c["url"], 0), pi + 1)
    return out


def classify(rec, task_dir, data_dir):
    tid = rec["id"]
    gt = os.path.join(data_dir, "tasks", tid, "ground_truth")
    diff = json.load(open(os.path.join(gt, "metadata.json"))).get("difficulty")
    fk = fail_kinds(task_dir) or Counter()
    logp = os.path.join(task_dir, "logs", "api_calls.jsonl")
    calls = [json.loads(l) for l in open(logp) if l.strip()] if os.path.exists(logp) else []
    claimed = any(c["url"].endswith("/complete_task") for c in calls) or rec.get("called_complete")
    writes = sum(is_write(c) for c in calls)
    rep = Counter(json.dumps([c["method"].lower(), c["url"], c.get("data")], sort_keys=True, default=str) for c in calls)
    max_rep = max(rep.values()) if rep else 0
    gt_calls = json.load(open(os.path.join(gt, "api_calls.json")))
    gp, mp = pages([c for c in gt_calls if "page_index" in (c.get("data") or {})] + []), pages(calls)
    gp = {u: k for u, k in gp.items() if k >= 2}  # お手本が 2 ページ以上めくった一覧の道具だけ
    short = [u for u, k in gp.items() if mp.get(u, 0) < k]
    if fk and set(fk) == {"答え"}:
        cls = "答えの形"
    elif claimed and writes == 0:
        cls = "書き込み0の申し出"
    elif not claimed and rec.get("stop") != "complete_task" and max_rep >= 5:
        cls = "くり返しで上限"
    elif short:
        cls = "読み残し"
    else:
        cls = "どれでもない"
    return {"id": tid, "difficulty": diff, "class": cls, "failed": sum(fk.values()), **dict(fk),
            "writes": writes, "max_repeat": max_rep, "short_lists": len(short), "steps": rec.get("steps"),
            "stop": rec.get("stop"), "tests_passed": rec.get("tests_passed")}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("exp_dir")
    ap.add_argument("--data", default=os.path.expanduser("~/w/appworld/data"))
    a = ap.parse_args()
    tot = Counter()
    for l in open(a.out):
        rec = json.loads(l)
        if rec.get("finished"):
            continue
        r = classify(rec, os.path.join(a.exp_dir, "tasks", rec["id"]), a.data)
        tot[r["class"]] += 1
        print(json.dumps(r, ensure_ascii=False))
    print(json.dumps({"id": "合計", **tot}, ensure_ascii=False))


if __name__ == "__main__":
    main()
