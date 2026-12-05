"""A17 の模擬の見直し (SPEC 14.8、A18 と A19)。sim_modes.py と同じ置き方に、2 つを足す。

A18 止めるのは仕事ではなく取り込み: モード 2s と 3s は、区切りで返事を待つ間も、いちばんありそうな答えで
    写しの中で先へ進める。直しでなければ写しを取り込み (待ちは重なって消える)、直しなら写しで進めた分を捨てる。
A19 聞く位置は前に寄せる: モード 3e は、前半の区切りだけ止まって聞き、後半は写しの中で最後まで進めて、
    終わりに差分を見せる (後半の直しは終わりに分かる)。
    直しが入る位置の軸 (前半に多い / 一様 / 後半に多い) を足す。

仕事の長さは runs/a1 の 6 件の実測。返事の遅れと直す割合は今日の記録 (spec の mode_replay.py)。
直しが後の仕事を捨てる割合 depend、選択の区切りの割合、手直しの量、要約の字数は仮定 (sim_modes.py の ASSUME)。
この模擬では取り消せない操作 (送信、支払い、削除) は出てこない。写しで進めて取り込みを待つ形は、
取り消せない操作をどのモードでも止めることと両立する (A18 の言い分)。時間の上では、その差は出ない。

  python3 sim_modes2.py > runs/sim_modes2.md
"""
import json
import os
import random
import statistics as st

from sim_modes import ASSUME, durations

HERE = os.path.dirname(os.path.abspath(__file__))
MODES = ["0", "1", "2", "3", "2s", "3s", "3e"]
POS = {"even": "一様", "early": "前半に多い", "late": "後半に多い"}


def one(mode, D, work, rng, A, pos):
    n = len(work)
    half = n / 2
    wts = [1.0 if pos == "even" else ((1.6 if i < half else 0.4) if pos == "early" else (0.4 if i < half else 1.6))
           for i in range(n)]
    s = sum(wts) / n
    wts = [w / s for w in wts]
    base = A["correct_rate"] / (A["choice_share"] * A["choice_lift"] + (1 - A["choice_share"]))
    wait = wasted = fix = 0.0
    corrections = shown = 0
    for i, w in enumerate(work):
        last = i == n - 1
        remaining = sum(work[i + 1:])
        choice = rng.random() < A["choice_share"]
        corr = rng.random() < min(1.0, base * (A["choice_lift"] if choice else 1.0) * wts[i])
        if last:  # 目的の終わりは、どのモードでも人が受け取る
            shown += 1
            wait += D
            if corr:
                corrections += 1
                fix += A["fix_frac"] * w
            continue
        stop = mode == "3" or (mode == "2" and choice) or (mode == "3e" and i < half)
        spec = mode == "3s" or (mode == "2s" and choice)
        notify = mode in ("1", "2", "2s") and not stop and not spec
        if stop:  # 待つ。主の仕事は進まない
            shown += 1
            wait += D
            if corr:
                corrections += 1
                fix += A["fix_frac"] * w
        elif spec or notify:  # 写しで (または知らせて) 進む。直しは D 後に届き、それまでに進めた分を捨てる
            shown += 1
            if corr:
                corrections += 1
                wasted += A["depend"] * min(D, remaining)
                fix += A["fix_frac"] * w
        else:  # 何も見せずに進む (0、2s の選択でない区切り、3e の後半)。直しは終わりに分かる
            if mode == "2s":
                shown += 1  # 2s は選択でない区切りでは知らせて進む (2 と同じ)
                if corr:
                    corrections += 1
                    wasted += A["depend"] * min(D, remaining)
                    fix += A["fix_frac"] * w
                continue
            if corr:
                corrections += 1
                wasted += A["depend"] * remaining
                fix += A["fix_frac"] * w
    total = sum(work) + wait + wasted + fix
    return dict(wait=wait, corrections=corrections, wasted=wasted, shown=shown * A["summary_chars"], total=total)


def table(rows, title):
    print("\n### " + title + "\n")
    print("| 直しの影響 | 直す割合 | 直しの位置 | 返事の遅れ | モード | 捨てた仕事 (分) | 人が読んだ字数 | 目的が終わるまで (分) | 人待ち (分) | 何も動いていない割合 |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    for m in rows:
        print("| %s | %d%% | %s | %d 分 | %s | %.1f | %.0f | %.1f | %.1f | %.0f%% |" % (
            {1.0: "後の仕事を捨てる", 0.25: "4 分の 1", 0.0: "独立"}[m["depend"]], round(m["cr"] * 100), POS[m["pos"]],
            m["D"] // 60, m["mode"], m["wasted"] / 60, m["shown"], m["total"] / 60, m["wait"] / 60, 100 * m["wait"] / m["total"]))


def run(work, dep, cr, pos, D, reps=2000):
    A = dict(ASSUME, depend=dep, correct_rate=cr)
    out = []
    for mode in MODES:
        rng = random.Random(7)
        rs = [one(mode, D, work, rng, A, pos) for _ in range(reps)]
        m = {k: st.mean(r[k] for r in rs) for k in rs[0]}
        m.update(mode=mode, D=D, depend=dep, cr=cr, pos=pos)
        out.append(m)
    return out


def main():
    work = durations()
    print("仕事の長さ (実測、runs/a1 の 6 件): %s 秒。仮定: %s。2000 回の平均。" % (
        [round(x) for x in work], ", ".join("%s=%s" % kv for kv in ASSUME.items() if kv[0] not in ("depend", "correct_rate"))))
    print("モード: 0 止まらない、1 知らせて進む、2 向きの変わり目だけ止まる、3 区切りで止まる、"
          "2s と 3s は待つ間も写しで進める (A18)、3e は前半だけ止まって聞き後半は写しで最後まで進める (A19)。")
    allrows = []
    rows = []
    for cr in (0.16, 0.32):
        for D in (180, 720, 3600):
            rows += run(work, 0.25, cr, "even", D)
    table(rows, "今日の記録に近い値 (直しが後の仕事の 4 分の 1 を捨てる)")
    allrows += rows
    rows = []
    for pos in ("early", "even", "late"):
        rows += run(work, 0.25, 0.32, pos, 720)
    table(rows, "直しの位置 (A19)。直し 32%、返事 12 分")
    allrows += rows
    rows = []
    for D in (180, 720, 3600):
        rows += run(work, 1.0, 0.32, "even", D)
    table(rows, "後の仕事が前の向きに全部乗る場合 (直し 32%)")
    allrows += rows
    json.dump(dict(assume=ASSUME, work=work, rows=allrows), open(os.path.join(HERE, "runs", "sim_modes2.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
