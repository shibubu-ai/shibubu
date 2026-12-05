"""inv30: 層では取れない 2 つの型（絞り込み漏れ、手順の組み立て）に当てる新しい手の、上限をモデルなしで数える。
手元の記録（inv10 の train と inv10b の易しい 2 組目の全往復）の、落ちた用事ごとに、お手本の解の書き込みとモデルの書き込みを比べる。数字と id だけを出す（P6）。

  cd ~/aw && python /home/user/murasaki/experiments/inv30/q0.py --out /home/user/murasaki/experiments/inv30/results/q0.json

型は bench/aw_fail_class.py と同じ決まりで分け、「どれでもない」だけを見る。その中を、書き込みの比べで 2 つに分ける:
  取りすぎ（絞り込み漏れ） モデルの書き込みが、お手本の書き込みを全部含み、そのうえ余計な書き込みがある
  組み立て違い            お手本の書き込みの一部が欠けている（モデルが書かなかった）、または別の道具の書き込みを使った
数える物（案ごと）:
  I13 条件を結果の隣に置く: 取りすぎの件のうち、お手本の書き込みの対象の行が共有する欄の値が、依頼文に文字として出てくる件数
  I14 書く前に「絞った行の一覧」を並べて見せる: 取りすぎの件のうち、余計な書き込みの対象の行が、お手本の対象の行と、依頼文の語での絞りで分けられる件数
  I15 似た用事の道具の並びを見せる（W5 の手前の形）: 組み立て違いの件のうち、欠けた書き込みの道具が、ほかの用事のお手本の解に同じアプリで出てくる件数
"""
import argparse, glob, json, os, re, sys
from collections import Counter

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import aw_fail_class as C


def norm(c):
    d = {k: v for k, v in (c.get("data") or {}).items() if k != "access_token"}
    return (c["method"].lower(), c["url"], json.dumps(d, sort_keys=True, default=str))


def writes(calls):
    return [c for c in calls if C.is_write(c)]


def words(s):
    return set(re.findall(r"[a-z0-9']+", s.lower()))


def leaves(x):
    if isinstance(x, dict):
        for v in x.values():
            yield from leaves(v)
    elif isinstance(x, list):
        for v in x:
            yield from leaves(v)
    elif x is not None and not isinstance(x, bool):
        yield x


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/aw/data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    # ほかの用事のお手本の解の、アプリごとの書き込みの道具
    lib = {}
    for t in os.listdir(os.path.join(a.data, "tasks")):
        p = os.path.join(a.data, "tasks", t, "ground_truth", "api_calls.json")
        if os.path.exists(p):
            for c in json.load(open(p)):
                if C.is_write(c):
                    lib.setdefault(t.split("_")[0], set()).add((c["method"].lower(), re.sub(r"/\d+", "/{id}", c["url"])))
    runs = []
    for out in sorted(glob.glob("runs/inv10b_s*.jsonl")) + sorted(glob.glob("runs/inv10_*.jsonl")):
        if out.endswith(".claims.jsonl"):
            continue
        exp = {"inv10b": None}.get(os.path.basename(out)[:6])
        base = os.path.basename(out)[:-6]
        expname = "inv10b_s" + base[-1] if base.startswith("inv10b_s") else ("inv10" if base == "inv10_train" else "inv10w" + base[-1])
        for l in open(out):
            r = json.loads(l)
            if not r.get("finished"):
                runs.append((r, os.path.join("experiments", "outputs", expname, "tasks", r["id"])))
    res = Counter()
    rows = []
    for rec, td in runs:
        tid = rec["id"]
        if not os.path.exists(td):
            continue
        gt = os.path.join(a.data, "tasks", tid, "ground_truth")
        info = C.classify(rec, td, a.data)
        res["failed_runs"] += 1
        res["class_" + info["class"]] += 1
        if info["class"] != "どれでもない":
            continue
        logp = os.path.join(td, "logs", "api_calls.jsonl")
        calls = [json.loads(l) for l in open(logp) if l.strip()] if os.path.exists(logp) else []
        gcalls = json.load(open(os.path.join(gt, "api_calls.json")))
        mw, gw = writes(calls), writes(gcalls)
        mset, gset = Counter(norm(c) for c in mw), Counter(norm(c) for c in gw)
        # 書き込みの比べは、(method, url) と、行を指す引数（id の欄）で。資格や時刻の違いは norm が落とす
        mu, gu = Counter((c["method"].lower(), c["url"]) for c in mw), Counter((c["method"].lower(), c["url"]) for c in gw)
        extra = sum((mu - gu).values()); missing = sum((gu - mu).values())
        kind = "取りすぎ" if extra > 0 and missing == 0 else ("組み立て違い" if missing > 0 else "書き込みは同じ形（値の違い）")
        res["none_" + kind] += 1
        rec_row = {"id": tid, "difficulty": info["difficulty"], "kind": kind, "extra_writes": extra, "missing_writes": missing, "model_writes": len(mw), "oracle_writes": len(gw)}
        instr = json.load(open(os.path.join(gt, "metadata.json"))) and open(os.path.join(td, "..", "..", "..", "..", "..", "data", "tasks", tid, "specs.json")).read() if False else None
        try:
            instruction = json.load(open(os.path.join(a.data, "tasks", tid, "specs.json")))
        except Exception:
            instruction = None
        itext = ""
        try:
            itext = json.load(open(os.path.join(a.data, "tasks", tid, "ground_truth", "public_data.json"))) and ""
        except Exception:
            pass
        # 依頼文: AppWorld の task.instruction を読む
        try:
            from appworld.task import Task
            itext = Task.load(tid).instruction
        except Exception:
            itext = ""
        iw = words(itext)
        if kind == "取りすぎ":
            ov = [json.loads(json.dumps(c.get("data") or {})) for c in gw]
            vals = [str(v).lower() for d in ov for v in leaves({k: x for k, x in d.items() if k != "access_token"})]
            cond_in_instr = any(w in iw for v in vals for w in words(v) if len(w) > 3)
            rec_row["oracle_target_value_in_instruction"] = bool(cond_in_instr)
            res["I13_upper"] += bool(cond_in_instr)
            ex = [c for c in mw if norm(c) not in gset]
            exv = [str(v).lower() for c in ex for v in leaves({k: x for k, x in (c.get("data") or {}).items() if k != "access_token"})]
            sep = bool(vals) and bool(exv) and not (set(vals) & set(exv)) and any(w in iw for v in vals for w in words(v) if len(w) > 3)
            rec_row["extra_separable_by_instruction_words"] = sep
            res["I14_upper"] += sep
        if kind == "組み立て違い":
            miss = [u for u in (gu - mu).elements()]
            app = tid.split("_")[0]
            covered = all(any(re.sub(r"/\d+", "/{id}", u[1]) == lu[1] and u[0] == lu[0] for lu in [x for s in (v for k2, v in lib.items() if k2 != app) for x in s]) for u in miss)
            rec_row["missing_tools_in_other_tasks_solutions"] = bool(covered)
            res["I15_upper"] += bool(covered)
        rows.append(rec_row)
    out = {"summary": dict(res), "rows": rows}
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump(out, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(out["summary"], ensure_ascii=False, indent=1))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
