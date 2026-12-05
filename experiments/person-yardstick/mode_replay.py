#!/usr/bin/env python3
"""区切りで止まるモード (SPEC 14.8、A17) の兼ね合いを、1 日の記録から見積もる。

モデルは回さない。記録から 3 つの値を取り、モード 0 (止まらない) とモード 3 (区切りで止まる) の
費用を、区切り 1 つあたりで比べる。

  区切り            = エージェントの出力 1 つ (会話の返信、スレッドの出力やマージ)
  返事の遅れ        = 区切りから、本人の次の発言までの時間
  直しが続いた割合  = 区切りの次の本人の発言が「直す」(C) だった割合
  遅れの間の出力    = その遅れの間に出たエージェントの出力の数 (止まらなければ進む分)

  モード 3 の費用 (区切り 1 つあたり) = 返事の遅れ (その目的は止まる)
  モード 0 の費用 (区切り 1 つあたり) = 直しが続いた割合 × 遅れの間の出力 (捨てるかもしれない分の上限)

使い方: mode_replay.py events-2026-11-30.csv [--from 秒] [--to 秒]
"""
import argparse, csv, statistics as st

def load(path):
    rows = []
    for r in csv.DictReader(open(path)):
        rows.append({"t": int(r["offset_s"]), "actor": r["actor"], "kind": r["kind"]})
    return sorted(rows, key=lambda r: r["t"])

def q(xs, p):
    xs = sorted(xs)
    return xs[min(len(xs) - 1, int(p * len(xs)))] if xs else 0

def main(path, t_from, t_to):
    rows = load(path)
    if t_from is not None: rows = [r for r in rows if r["t"] >= t_from]
    if t_to is not None: rows = [r for r in rows if r["t"] <= t_to]
    person = [r for r in rows if r["actor"] == "person"]
    agent = [r for r in rows if r["actor"] == "agent"]
    span = rows[-1]["t"] - rows[0]["t"]
    lags, n_c, during, answered = [], 0, [], 0
    # 続けて出た出力は 1 つの区切りの束として数える (本人の発言で区切る)
    bundles, prev_person = [], True
    for r in rows:
        if r["actor"] == "agent":
            if prev_person: bundles.append([r])
            else: bundles[-1].append(r)
            prev_person = False
        else:
            prev_person = True
    for m in agent:
        nxt = next((p for p in person if p["t"] > m["t"]), None)
        if nxt is None: continue
        answered += 1
        lag = nxt["t"] - m["t"]
        lags.append(lag)
        if nxt["kind"] == "C": n_c += 1
        during.append(sum(1 for a in agent if m["t"] < a["t"] <= nxt["t"]))
    kinds = {}
    for p in person: kinds[p["kind"]] = kinds.get(p["kind"], 0) + 1
    pc = n_c / answered if answered else 0
    print(f"時間 {span/3600:.2f} 時間、本人の発言 {len(person)} 件、エージェントの出力 (区切り) {len(agent)} 件、"
          f"本人の発言で区切った束 {len(bundles)} 個")
    print(f"返事の遅れ: 中央値 {st.median(lags)/60:.1f} 分、平均 {st.mean(lags)/60:.1f} 分、9 割 {q(lags,0.9)/60:.1f} 分、最大 {max(lags)/60:.1f} 分")
    print(f"区切りの次の発言が「直す」だった割合: {n_c}/{answered} = {100*pc:.0f}%")
    print(f"遅れの間に出たエージェントの出力: 平均 {st.mean(during):.1f} 件、中央値 {st.median(during):.0f} 件")
    wait3 = sum(lags)
    # 束で数える: 束の最後の出力から次の発言まで (並んで動く目的が 1 回の発言で全部進むとした下限)
    wait3_b = 0
    for b in bundles:
        nxt = next((p for p in person if p["t"] > b[-1]["t"]), None)
        if nxt: wait3_b += nxt["t"] - b[-1]["t"]
    print(f"モード 3 (区切りで止まる) の待ち: 出力ごとに数えると合計 {wait3/3600:.1f} 時間 (上限、目的が全部別々に止まる)、"
          f"束ごとに数えると {wait3_b/3600:.2f} 時間 = この時間帯の {100*wait3_b/span:.0f}% (下限、1 回の発言で全部進む)")
    waste0 = pc * st.mean(during)
    print(f"モード 0 (止まらない) の捨てるかもしれない出力: 区切り 1 つあたり {waste0:.2f} 件 (上限)、"
          f"合計 {waste0*answered:.0f} 件 / 出力 {len(agent)} 件 = {100*waste0*answered/len(agent):.0f}%")

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--from", dest="t_from", type=int, default=None)
    ap.add_argument("--to", dest="t_to", type=int, default=None)
    a = ap.parse_args()
    main(a.path, a.t_from, a.t_to)
