"""止まりの物差しを、仕事の記録から出す (SPEC 13 章 A11、os-structure.md 9.6 の A5「止まりの物差し」)。

モデルは回さない。記録を読んで数えるだけ。

記録の形 (1 行 1 遷移、JSON Lines。A5 の仕事のジャーナルに書く行と同じ):
  {"t": 秒, "goal": "目的", "task": "仕事", "to": "状態", "reason": 理由の番号 (止まる側の遷移だけ), "marked": true/false (人待ちのとき)}
状態: run (動いている) / ready (動けるが順番待ち) / tool (道具待ち) / human (人待ち) / idle (止まり。次が起きない) / done (終わり)
理由 (SPEC 14.2): 1 仕事が終わって次がない / 2 待ち (道具、計測、ほかの結果) / 3 聞いて止まる / 4 鍵や権限 /
                  5 次の向きが決まっていない / 6 終わっていないのに終わったと思った / 7 落ちた
人待ちの marked: 取り返しのつかない操作 (段 4) の印があって止まったか。false は「印のない所で止まった」= 不具合として数える。

出すもの:
  - 仕事ごとの時間の内訳 (run、ready、tool、human、idle)
  - 止まった理由ごとの時間 (1〜7)
  - 人待ち: 印あり / 印なし (不具合)
  - 合計の「何も動いていない時間」と、仕事 1 つずつの止まりの和の差 (合計の物差しが隠す分)

使い方:
  python3 stoplog.py journal.jsonl
  python3 stoplog.py --from-coding ../layer-split/coding_results.jsonl   (coding_task の記録を遷移に直して数える)
  python3 stoplog.py --from-events events.csv                            (offset_s,actor,thread の CSV。スレッドごとに直す)
"""
import argparse, csv, json, sys
from collections import defaultdict

STATES = ["run", "ready", "tool", "human", "idle", "done"]
MOVING = {"run", "tool"}          # 何かが進んでいる (道具が動いているのも進み)
STOPPED = {"ready", "human", "idle"}
REASONS = {1: "仕事が終わって次がない", 2: "待ち", 3: "聞いて止まる", 4: "鍵や権限", 5: "向きが決まっていない",
           6: "終わったと思った", 7: "落ちた"}


def intervals(rows, end=None):
    """遷移の列を (仕事, 状態, 理由, 印, 始め, 終わり) の区間に直す。"""
    rows = sorted(rows, key=lambda r: r["t"])
    end = end if end is not None else (rows[-1]["t"] if rows else 0)
    cur = {}
    out = []
    for r in rows:
        k = (r.get("goal", ""), r["task"])
        if k in cur:
            st, t0, reason, marked = cur[k]
            out.append((k, st, reason, marked, t0, r["t"]))
        cur[k] = (r["to"], r["t"], r.get("reason"), r.get("marked"))
    for k, (st, t0, reason, marked) in cur.items():
        if st != "done":
            out.append((k, st, reason, marked, t0, end))
    return out, end


def measure(rows, end=None):
    iv, end = intervals(rows, end)
    start = min((r["t"] for r in rows), default=0)
    per = defaultdict(lambda: defaultdict(float))
    by_reason = defaultdict(float)
    human = {"marked": 0.0, "unmarked": 0.0}
    for k, st, reason, marked, t0, t1 in iv:
        d = max(0.0, t1 - t0)
        per[k][st] += d
        if st in STOPPED and st != "ready":
            by_reason[reason or 0] += d
        if st == "human":
            human["marked" if marked else "unmarked"] += d
    # 合計の物差し: どの仕事も進んでいない時間
    pts = sorted({start, end} | {t for _, _, _, _, a, b in iv for t in (a, b)})
    none_moving = 0.0
    for a, b in zip(pts, pts[1:]):
        mid = (a + b) / 2
        if not any(st in MOVING and t0 <= mid < t1 for _, st, _, _, t0, t1 in iv):
            none_moving += b - a
    each_stopped = sum(v for k in per for s, v in per[k].items() if s in STOPPED)
    return {"span": end - start, "per_task": {"/".join(k).strip("/"): dict(v) for k, v in per.items()},
            "by_reason": {REASONS.get(r, "理由なし"): v for r, v in by_reason.items()},
            "human": human, "total_none_moving": none_moving, "sum_each_stopped": each_stopped}


def from_coding(path):
    """coding_task.py の 1 件の記録 (最後の行) を遷移に直す。モデルの往復は run、道具は tool。"""
    rec = [json.loads(l) for l in open(path)][-1]
    t, rows = 0.0, []
    for i, s in enumerate(rec["steps"]):
        model = (s["prefill_ms"] + s["decode_ms"]) / 1000
        rows.append({"t": t, "goal": "coding", "task": "fix", "to": "run"})
        t += model
        for tl in s["tools"]:
            rows.append({"t": t, "goal": "coding", "task": "fix", "to": "tool", "reason": 2})
            t += tl["wall_ms"] / 1000
    rows.append({"t": t, "goal": "coding", "task": "fix", "to": "done" if rec["solved"] else "idle", "reason": None if rec["solved"] else 6})
    return rows, t


def from_events(path, gap=600):
    """offset_s,actor,thread の CSV (actor は person か agent) を、スレッドごとの遷移に直す。
    エージェントの出力のあと gap 秒以上次の出力がなければ、その後は止まり (idle、理由 1) とみなす。
    次が本人の発言なら、止まっていた区間を人待ちに直す (印なし。止まってよい場所かは記録からは分からないので、
    印のある止まりは thread の列とは別に 'marked' 列で渡す)。"""
    ev = defaultdict(list)
    for r in csv.DictReader(open(path)):
        ev[r.get("thread") or "all"].append((float(r["offset_s"]), r["actor"], r.get("marked") == "1"))
    rows, end = [], 0.0
    for th, es in ev.items():
        es.sort()
        for (t, actor, marked), nxt in zip(es, es[1:] + [None]):
            end = max(end, t)
            if actor == "agent":
                rows.append({"t": t, "task": th, "to": "run"})
                if nxt is None or nxt[0] - t >= gap:
                    stop_to = "human" if nxt and nxt[1] == "person" else "idle"
                    rows.append({"t": t + 60, "task": th, "to": stop_to, "reason": 3 if stop_to == "human" else 1, "marked": marked})
            else:
                rows.append({"t": t, "task": th, "to": "run"})
    return rows, end


def report(m):
    h = lambda s: "%d 分" % round(s / 60) if s >= 60 else "%.1f 秒" % s
    print("記録の長さ: %s" % h(m["span"]))
    for k, v in m["per_task"].items():
        print("  %-24s %s" % (k, "、".join("%s %s" % (s, h(v.get(s, 0))) for s in STATES if v.get(s))))
    print("止まった理由:", "、".join("%s %s" % (r, h(v)) for r, v in m["by_reason"].items()) or "なし")
    print("人待ち: 印あり %s、印なし (不具合) %s" % (h(m["human"]["marked"]), h(m["human"]["unmarked"])))
    print("合計で何も進んでいない時間: %s / 仕事 1 つずつの止まりの和: %s (合計が隠す分: %s)" % (
        h(m["total_none_moving"]), h(m["sum_each_stopped"]), h(max(0, m["sum_each_stopped"] - m["total_none_moving"]))))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("journal", nargs="?")
    ap.add_argument("--from-coding")
    ap.add_argument("--from-events")
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    if a.from_coding:
        rows, end = from_coding(a.from_coding)
    elif a.from_events:
        rows, end = from_events(a.from_events)
    else:
        rows = [json.loads(l) for l in open(a.journal)]
        end = None
    m = measure(rows, end)
    print(json.dumps(m, ensure_ascii=False, indent=1)) if a.json else report(m)


if __name__ == "__main__":
    main()
