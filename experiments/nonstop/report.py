"""止まらない試作の記録 (runs/<腕>/events.jsonl、busy.jsonl、tasks/*/result.json) から、SPEC 14 章の物差しを出す。

  python3 report.py runs/a1 runs/a1_a5_crash ...   > RESULTS 用の表 (Markdown)

人を待つ時間は実際には待っていないので、今日の記録 (experiments/person-yardstick/events-2026-11-30.csv) の
「エージェントの出力から本人の次の発言まで」の中央値と平均を入れて、2 通りで出す。
"""
import csv
import glob
import json
import math
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def human_latency():
    rows = list(csv.DictReader(open(os.path.join(HERE, "..", "person-yardstick", "events-2026-11-30.csv"))))
    gaps, last = [], None
    for r in rows:
        t = float(r["offset_s"])
        if r["actor"] == "agent":
            last = t
        elif last is not None:
            gaps.append(t - last)
            last = None
    return st.median(gaps), st.mean(gaps), len(gaps)


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0, c - h) * 100, min(1, c + h) * 100)


def union(intervals):
    tot, end = 0.0, None
    for s, e in sorted(intervals):
        if end is None or s > end:
            tot += e - s
            end = e
        elif e > end:
            tot += e - end
            end = e
    return tot


def load(d):
    ev = [json.loads(x) for x in open(os.path.join(d, "events.jsonl"))]
    res = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "tasks", "*", "result.json")))]
    busy = []
    if os.path.exists(os.path.join(d, "busy.jsonl")):
        busy = [json.loads(x) for x in open(os.path.join(d, "busy.jsonl"))]
    return ev, res, busy


def intervals(ev, a, b, key=("task", "step")):
    open_, out = {}, []
    for e in ev:
        k = tuple(e.get(x) for x in key)
        if e["ev"] == a:
            open_[k] = e["t"]
        elif e["ev"] == b and k in open_:
            out.append((open_.pop(k), e["t"]))
    return out


def analyze(d, H):
    ev, res, busy = load(d)
    start = next(e for e in ev if e["ev"] == "run_start")
    # 入れ物ごと止まって続きから回したときは、区間ごとに足す (止まっていた間は数えず、outage として別に出す)
    span, seg, outage_gap = 0.0, None, 0.0
    last_t = None
    for e in ev:
        if e["ev"] == "run_start":
            if seg is not None:
                span += last_t - seg
                outage_gap += e["t"] - last_t
            seg = e["t"]
        elif e["ev"] == "run_end" and seg is not None:
            span += e["t"] - seg
            seg = None
        if e["ev"] != "outage":
            last_t = e["t"]
    if seg is not None:
        span += last_t - seg
    k = start["k"]
    n = len(res)
    model = intervals(ev, "model_start", "model_end")
    tool = intervals(ev, "exec_start", "exec_end")
    plan = intervals(ev, "plan_start", "plan_end", key=("task",))
    waits = [e for e in ev if e["ev"] == "human_wait" and e.get("task") is not None]
    waits.append(next(e for e in ev if e["ev"] == "human_wait"))  # 最初に渡す 1 回 (続きから回した分は数えない)
    kinds = {}
    for w in waits:
        kinds[w["kind"]] = kinds.get(w["kind"], 0) + 1
    nudges = sum(1 for e in ev if e["ev"] == "nudge")
    out = dict(name=os.path.basename(d.rstrip("/")), parts=start["parts"], k=k, n=n, span=span,
               finished=sum(r["finished"] for r in res), claimed=sum(r["called_complete"] for r in res),
               false_done=sum(1 for r in res if r["called_complete"] and not r["finished"]),
               steps=sum(r["steps"] for r in res), text_only=sum(r["text_only"] for r in res), nudges=nudges,
               signals=len(waits), kinds=kinds,
               no_signal_done=sum(1 for r in res if r["signals"] == 0),
               next_without_signal=(n - 1) if "A1" in start["parts"] else 0,
               model_busy=union(model + plan), tool_busy=union(tool), plan_s=sum(e - s for s, e in plan),
               plans_used=sum(1 for e in ev if e["ev"] == "plan_end" and e.get("used")),
               tool_L=start["tool_L"], tool_C=start["tool_C"], outage_gap=outage_gap,
               outages=[e for e in ev if e["ev"] == "outage"])
    moving = union(model + tool + plan)
    out["idle_real"] = span - moving  # 本当に何も動いていない時間 (道具の待ちは「外が動いている」に数える)
    for name, h in H.items():
        virt = len(waits) * h
        out["idle_frac_" + name] = (out["idle_real"] + virt) / (span + virt)
        out["span_" + name] = span + virt
    if busy:
        out["model_busy_frac_sampled"] = sum(1 for _, b in busy if any(b)) / len(busy)
    out["model_busy_frac"] = out["model_busy"] / span
    # 落ちてから戻るまで
    crashes = []
    for i, e in enumerate(ev):
        if e["ev"] != "crash":
            continue
        tid, nstep = e["task"], e["step"]
        rest = next((x for x in ev[i:] if x["ev"] == "restored" and x["task"] == tid), None)
        prog = next((x for x in ev[i:] if x["ev"] == "step_done" and x["task"] == tid and x["step"] > nstep), None)
        inflight = next((x for x in reversed(ev[:i]) if x["ev"] == "model_start" and x["task"] == tid), None)
        started = next((x for x in ev if x["ev"] == "started" and x["task"] == tid), None)
        lost_steps = nstep - rest["step"] if rest else None
        crashes.append(dict(task=tid, step=nstep, restore_s=(rest["t"] - e["t"]) if rest else None,
                            to_next_step_s=(prog["t"] - e["t"]) if prog else None, lost_steps=lost_steps,
                            lost_inflight_s=(e["t"] - inflight["t"]) if inflight and inflight["t"] > (started or e)["t"] else 0,
                            redo_s=(e["t"] - started["t"]) if started else None))
    out["crashes"] = crashes
    # 同じ記録から出せる「今のやり方」と「道具の遅さを足した 1 件ずつ」
    out["cf_base_signals"] = 1 + (n - 1) + nudges  # 最初に渡す + 次の用事を渡す + 文だけの返事に「続けて」
    ext = sum(e.get("ext", 0) for e in ev if e["ev"] == "exec_end")
    new_apps = sum(e.get("new_apps", 0) for e in ev if e["ev"] == "exec_end")
    out["ext_calls"], out["new_apps"] = ext, new_apps
    return out


def fmt_pct(x):
    return "%.0f%%" % (100 * x)


def main():
    med, mean, ng = human_latency()
    H = {"med": med, "mean": mean}
    rows = [analyze(d, H) for d in sys.argv[1:]]
    print("人の返事までの時間 (今日の記録 %d 回): 中央値 %.0f 秒、平均 %.0f 秒\n" % (ng, med, mean))
    print("| 腕 | 用事 | 終わった (95%% の幅) | 申告違い | 往復 | 文だけの返事 | OS が起こした次の一歩 | 人の合図 | 合図なしで次の用事へ | 合計の時間 (分) | 何も動いていない (人の返事 中央値 / 平均) | モデルが動いていた |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        lo, hi = wilson(r["finished"], r["n"])
        print("| %s | %d | %d/%d (%.0f〜%.0f%%) | %d/%d | %d | %d | %d | %d %s | %d | %.1f | %s / %s | %s |" % (
            r["name"], r["n"], r["finished"], r["n"], lo, hi, r["false_done"], r["claimed"], r["steps"], r["text_only"],
            r["nudges"], r["signals"], json.dumps(r["kinds"]), r["next_without_signal"], r["span"] / 60,
            fmt_pct(r["idle_frac_med"]), fmt_pct(r["idle_frac_mean"]), fmt_pct(r["model_busy_frac"])))
    print()
    for r in rows:
        if "A1" in r["parts"] and not r["crashes"]:
            sig = r["cf_base_signals"]
            for nm, h in H.items():
                virt = sig * h
                print("- %s の記録で、今のやり方 (文だけの返事と用事の切れ目で人を待つ) なら: 人の合図 %d 回、"
                      "何も動いていない %s、合計 %.1f 分 (人の返事 %s)" % (
                          r["name"], sig, fmt_pct((r["idle_real"] + virt) / (r["span"] + virt)), (r["span"] + virt) / 60,
                          "中央値" if nm == "med" else "平均"))
            print("- %s: 外のアプリの API 呼び出し %d 回、最初の接続 %d 回" % (r["name"], r["ext_calls"], r["new_apps"]))
        if r["plan_s"]:
            print("- %s: 下調べ (A7) %.0f 秒、始まる前に間に合って使った %d 件" % (r["name"], r["plan_s"], r["plans_used"]))
        for c in r["crashes"]:
            if c["restore_s"] is None:
                print("- %s: 落とした %s (%d 往復目の後)。写しがないので人が気づいてから最初からやり直し。やり直した分 %.0f 秒" % (
                    r["name"], c["task"], c["step"], c["redo_s"] or -1))
                continue
            print("- %s: 落とした %s (%d 往復目の後)。戻るまで %.1f 秒、次の往復が終わるまで %.1f 秒、失った往復 %s、"
                  "途中で失ったモデルの計算 %.1f 秒。今のやり方 (最初からやり直し) なら、やり直す分 %.0f 秒 + 人が気づくまで" % (
                      r["name"], c["task"], c["step"], c["restore_s"] or -1, c["to_next_step_s"] or -1, c["lost_steps"],
                      c["lost_inflight_s"], c["redo_s"] or -1))
    json.dump(rows, open(os.path.join(HERE, "runs", "summary.json"), "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
