"""人の段の物差し: 発言の記録から、目的を渡す側の手間と時間の内訳を出す。

入力は 1 行 1 出来事の CSV。発言の本文は入れない。

  offset_s  最初の発言からの秒
  actor     person (本人) か agent (エージェント)
  where     chat (プロジェクトの会話) か thread (スレッドの中)
  kind      本人の発言の種類 (下の KINDS)。agent の行は空
  chars     文字数。スレッドの中のエージェントの返信は時刻だけで、0

使い方:
  python3 experiments/person-yardstick/yardstick.py experiments/person-yardstick/events-2026-11-30.csv
  python3 experiments/person-yardstick/yardstick.py <csv> --to 43174     # ある時刻まで (秒)
  python3 experiments/person-yardstick/yardstick.py <csv> --from 43175   # ある時刻から

種類は人が読んで付ける。付けた人の読み取りが入るので、境目の数件は動きうる。
"""
import csv
import statistics as st
import sys
from collections import Counter

KINDS = [
    ("G", "渡す", "新しい目的や仕事を渡す"),
    ("C", "直す", "渡した目的の向きを直す、足す、決める"),
    ("P", "教える", "判断の基準や優先順位を教える"),
    ("F", "事実", "エージェントが知らない事実を渡す"),
    ("Q", "問う", "案への疑問や、理解のための質問"),
    ("A", "許す", "許可や承認だけを伝える"),
    ("K", "手間", "準備や設定の作業、その不満"),
    ("R", "促す", "続きを促すだけ"),
]
CONTENT, QUESTION, EMPTY = "GCPF", "Q", "AKR"
BLOCK_GAP = 1800   # 本人の発言がこれ以上空いたら、いた時間帯を区切る (秒)
STOP_GAP = 600     # エージェントの最後の出力からこれ以上空いたら「何も動いていない」と数える (秒)
READ_CPM = (500, 600)  # 読む速さの仮定 (1 分あたりの文字数)


def hms(s):
    s = int(round(s))
    if s >= 3600:  # 1 時間以上は分に丸める
        m = int(round(s / 60))
        return f"{m // 60} 時間 {m % 60:02d} 分"
    m, sec = divmod(s, 60)
    return f"{m} 分 {sec:02d} 秒" if m else f"{sec} 秒"


def pct(a, b):
    return f"{100 * a / b:.0f}%"


def load(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            rows.append(dict(t=int(r["offset_s"]), actor=r["actor"], where=r["where"],
                             kind=r["kind"], chars=int(r["chars"])))
    rows.sort(key=lambda r: r["t"])
    return rows


def main(path, t_from=None, t_to=None):
    rows = load(path)
    if t_from is not None:
        rows = [r for r in rows if r["t"] >= t_from]
    if t_to is not None:
        rows = [r for r in rows if r["t"] <= t_to]
    P = [r for r in rows if r["actor"] == "person"]
    A = [r for r in rows if r["actor"] == "agent"]
    n = len(P)
    span = P[-1]["t"] - P[0]["t"]
    typed = sum(r["chars"] for r in P)
    chat_out = [r for r in A if r["where"] == "chat"]
    read = sum(r["chars"] for r in chat_out)

    print(f"## 全体\n")
    print(f"- 最初の発言から最後の発言まで: {hms(span)}")
    print(f"- 本人の発言: {n} 件 (会話 {sum(1 for r in P if r['where'] == 'chat')}、スレッドの中 {sum(1 for r in P if r['where'] == 'thread')})")
    print(f"- 会話に出たエージェントの返信: {len(chat_out)} 件")

    print(f"\n## 人の手間\n")
    print(f"- 書いた量: {typed} 字。中央値 {st.median(r['chars'] for r in P):.0f} 字、平均 {typed / n:.0f} 字、最長 {max(r['chars'] for r in P)} 字")
    print(f"- 30 字以下: {sum(1 for r in P if r['chars'] <= 30)} 件 ({pct(sum(1 for r in P if r['chars'] <= 30), n)})。60 字以下: {sum(1 for r in P if r['chars'] <= 60)} 件 ({pct(sum(1 for r in P if r['chars'] <= 60), n)})")
    print(f"- 読んだ量 (会話の返信だけ): {read} 字。書いた量の {read / typed:.1f} 倍。1 分 {READ_CPM[0]}〜{READ_CPM[1]} 字で読むと {read / READ_CPM[1]:.0f}〜{read / READ_CPM[0]:.0f} 分")

    print(f"\n## 発言の種類\n")
    print("| 種類 | 中身 | 件数 | 割合 | 字数 | 字数の割合 |")
    print("|---|---|---|---|---|---|")
    c = Counter(r["kind"] for r in P)
    for k, name, desc in KINDS:
        ch = sum(r["chars"] for r in P if r["kind"] == k)
        print(f"| {name} | {desc} | {c[k]} | {pct(c[k], n)} | {ch} | {pct(ch, typed)} |")
    grp = lambda ks: sum(c[k] for k in ks)
    print(f"\n- 目的の中身 (渡す、直す、教える、事実): {grp(CONTENT)} 件 ({pct(grp(CONTENT), n)})")
    print(f"- 問い: {grp(QUESTION)} 件 ({pct(grp(QUESTION), n)})")
    print(f"- 目的の中身がない発言 (許す、手間、促す): {grp(EMPTY)} 件 ({pct(grp(EMPTY), n)})")
    g = c["G"]
    if g:
        print(f"- 渡す 1 件あたり: 直す {c['C'] / g:.1f} 件、教える {c['P'] / g:.1f} 件")

    print(f"\n## 時間\n")
    blocks = [[P[0]]]
    for a, b in zip(P, P[1:]):
        (blocks.append([b]) if b["t"] - a["t"] > BLOCK_GAP else blocks[-1].append(b))
    present = sum(bl[-1]["t"] - bl[0]["t"] for bl in blocks)
    print(f"- 本人がいた時間帯 (発言の間が {BLOCK_GAP // 60} 分を超えたら区切る): 合計 {hms(present)}。" +
          "、".join(f"{hms(bl[-1]['t'] - bl[0]['t'])}に {len(bl)} 件" for bl in blocks))
    if present:
        print(f"- いた時間帯の中では、{hms(present / (n - len(blocks)))}に 1 回、1 時間に {n / (present / 3600):.1f} 回の発言")
    iv = sorted(b["t"] - a["t"] for a, b in zip(P, P[1:]))
    print(f"- 発言の間隔: 中央値 {hms(st.median(iv))}。1 分以内 {sum(1 for x in iv if x <= 60)} 回、5 分以内 {sum(1 for x in iv if x <= 300)} 回、{BLOCK_GAP // 60} 分超 {sum(1 for x in iv if x > BLOCK_GAP)} 回 (全 {len(iv)} 回)")
    first = sorted(min(x["t"] for x in A if x["t"] > r["t"]) - r["t"] for r in P if any(x["t"] > r["t"] for x in A))
    print(f"- 発言からエージェントの最初の返事まで: 中央値 {hms(st.median(first))}、9 割が {hms(first[int(0.9 * len(first))])}以内")
    after = []
    for r in P[1:]:
        prev = max((x for x in rows if x["t"] < r["t"]), key=lambda x: x["t"])
        if prev["actor"] == "agent":
            after.append(r["t"] - prev["t"])
    after.sort()
    print(f"- エージェントの出力から本人の次の発言まで: 中央値 {hms(st.median(after))}、4 分の 3 が {hms(after[int(0.75 * len(after))])}以内 ({len(after)} 回)")

    work = short = long_ = longest = 0
    stops = []
    for a, b in zip(P, P[1:]):
        outs = [x["t"] for x in A if a["t"] < x["t"] < b["t"]]
        last = max(outs) if outs else a["t"]
        work += last - a["t"]
        longest = max(longest, last - a["t"])
        idle = b["t"] - last
        if outs and idle >= STOP_GAP:
            long_ += idle
            stops.append((a["t"], last - a["t"], idle, b["kind"]))
        else:
            short += idle
    name = {k: nm for k, nm, _ in KINDS}
    print(f"\n### {hms(span)}の内訳\n")
    print("| 何の時間か | 時間 | 割合 |")
    print("|---|---|---|")
    print(f"| エージェントが出力を続けていた (本人の発言から、次の発言までの最後の出力まで) | {hms(work)} | {pct(work, span)} |")
    print(f"| 本人が読み、考え、書いていた ({STOP_GAP // 60} 分未満の間) | {hms(short)} | {pct(short, span)} |")
    print(f"| 何も動いていない (エージェントの最後の出力から {STOP_GAP // 60} 分以上) | {hms(long_)} | {pct(long_, span)} |")
    print(f"\n### 何も動いていなかった {len(stops)} 回\n")
    print("| 始まり (最初の発言から) | エージェントが動いた時間 | そのあと止まっていた時間 | 再開させた発言 |")
    print("|---|---|---|---|")
    for t, w, idle, k in stops:
        print(f"| {hms(t)} | {hms(w)} | {hms(idle)} | {name[k]} |")
    by_r = sum(idle for _, _, idle, k in stops if k == "R")
    print(f"\n- 「促す」だけで再開した分: {hms(by_r)} ({pct(by_r, span)})")
    print(f"- 本人の発言なしでエージェントが出力を続けた最長: {hms(longest)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("path")
    ap.add_argument("--from", dest="t_from", type=int, default=None, help="この秒から (最初の発言からの秒)")
    ap.add_argument("--to", dest="t_to", type=int, default=None, help="この秒まで")
    a = ap.parse_args()
    main(a.path, a.t_from, a.t_to)
