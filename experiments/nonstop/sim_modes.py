"""A17 (SPEC 14.8): 区切りで止まるかどうかのモード 0〜3 を、時間だけを写した模擬で比べる。モデルは回さない。

仕事の長さは実測 (runs/a1 の 6 件の用事、1 件ごとの秒) を使う。台本の人は、決まった遅れ D で返事をし、
区切りごとに決まった割合で向きを直す。直しは「その区切りより後に、古い向きで進めた仕事」を捨てさせ、
区切りの前の仕事は f の割合だけ手直しが要る、と置く (置き方は下の ASSUME。数字は仮定で、実測ではない)。

モード:
  0 止まらない      区切りで何も見せずに進む。人が見るのは目的の終わりだけ
  1 知らせて進む    区切りで要約を出し、待たずに進む。直しは返事が届いた時点で効き、それまでの先の仕事は捨てる
  2 向きの変わり目だけ止まる  区切りのうち「選択」の区切りだけ 3 と同じ、ほかは 1 と同じ
  3 区切りで止まる  区切りで返事を待つ。待つ間は取り消せる下調べだけ (主の仕事は進まない)

  python3 sim_modes.py            > 表 (Markdown)
"""
import json
import os
import random
import statistics as st

HERE = os.path.dirname(os.path.abspath(__file__))

ASSUME = dict(
    correct_rate=0.32,      # 区切りの次の発言が「直す」だった割合 (今日の記録、spec の mode_replay.py: 朝 32%、午後 16%)
    choice_share=0.35,      # 区切りのうち「選択」の区切りの割合 (公開値: エージェントが自分から止まる理由の 35% がやり方の選択)
    choice_lift=2.0,        # 選択の区切りでは直される割合が何倍か (仮定。全体の割合は correct_rate に合わせる)
    fix_frac=0.5,           # 直された区切りの前の仕事のうち、手直しが要る割合 (仮定)
    summary_chars=300,      # 区切りの要約 1 回で人に見せる字数 (仮定)
    depend=1.0,             # 直しが後の仕事を捨てさせる割合。1 = 後の仕事は前の向きの上に立つ (このプロジェクト)、0 = 用事は互いに独立 (AppWorld)
)


def durations():
    ev = [json.loads(x) for x in open(os.path.join(HERE, "runs", "a1", "events.jsonl"))]
    st_, d = {}, []
    for e in ev:
        if e["ev"] == "started":
            st_[e["task"]] = e["t"]
        if e["ev"] == "task_end" and e["task"] in st_ and e.get("steps", 0) > 0:
            d.append(e["t"] - st_[e["task"]])
    return d


def one(mode, D, work, rng, A):
    """1 回分。返すもの: 人待ち、何も動いていない、直しの回数、捨てた仕事の秒、見せた字数、目的が終わるまで。"""
    c_other = A["correct_rate"] / (A["choice_share"] * A["choice_lift"] + (1 - A["choice_share"]))
    c_choice = c_other * A["choice_lift"]
    n = len(work)
    wait = wasted = fix = 0.0
    corrections = shown = 0
    for i, w in enumerate(work):
        last = i == n - 1
        remaining = sum(work[i + 1:])
        choice = rng.random() < A["choice_share"]
        corr = rng.random() < (c_choice if choice else c_other)
        if last or mode == 3 or (mode == 2 and choice):  # 止まって返事を待つ (目的の終わりは、どのモードでも人が受け取る)
            shown += 1
            wait += D
            if corr:
                corrections += 1
                fix += A["fix_frac"] * w
        elif mode in (1, 2):  # 知らせて進む。直しは D 後に届き、それまでに先へ進めた分を捨ててやり直す
            shown += 1
            if corr:
                corrections += 1
                wasted += A["depend"] * min(D, remaining)
                fix += A["fix_frac"] * w
        else:  # モード 0: 何も見せない。直しは目的の終わりに分かり、その区切りより後の仕事を全部やり直す
            if corr:
                corrections += 1
                wasted += A["depend"] * remaining
                fix += A["fix_frac"] * w
    total = sum(work) + wait + wasted + fix
    return dict(wait=wait, idle=wait, corrections=corrections, wasted=wasted, shown=shown * A["summary_chars"], total=total)


def main():
    work = durations()
    A = ASSUME
    reps = 2000
    print("仕事の長さ (実測、runs/a1 の 6 件): %s 秒、合計 %.0f 秒\n" % ([round(x) for x in work], sum(work)))
    print("仮定: " + ", ".join("%s=%s" % kv for kv in A.items() if kv[0] not in ("depend", "correct_rate")) + "。%d 回の平均。\n" % reps)
    print("| 後の仕事への影響 | 直す割合 | 返事の遅れ | モード | 人待ち (分) | 何も動いていない割合 | 直された回数 | 捨てた仕事 (分) | 人に見せた字数 | 目的が終わるまで (分) |")
    print("|---|---|---|---|---|---|---|---|---|---|")
    out = []
    for dep in (1.0, 0.25, 0.0):  # 0.25 は今日の記録に近い値 (止まらない場合に捨てるかもしれない出力は上限 18〜30%、spec の見積もり)
     for cr in (0.16, 0.32):
      A = dict(ASSUME, depend=dep, correct_rate=cr)
      for D in (180, 720, 3600):  # 区切りから本人の次の発言まで: 中央値 2〜3 分、9 割 12 分、いない時間を含む長い場合 (今日の記録)
        for mode in (0, 1, 2, 3):
            rng = random.Random(7)
            rs = [one(mode, D, work, rng, A) for _ in range(reps)]
            m = {k: st.mean(r[k] for r in rs) for k in rs[0]}
            m.update(D=D, mode=mode, depend=dep, correct_rate=cr)
            out.append(m)
            print("| %s | %d%% | %d 分 | %d | %.1f | %.0f%% | %.2f | %.1f | %.0f | %.1f |" % (
                {1.0: "後の仕事を捨てる", 0.25: "4 分の 1 を捨てる", 0.0: "独立"}[dep], round(cr * 100), D // 60, mode, m["wait"] / 60, 100 * m["idle"] / m["total"], m["corrections"], m["wasted"] / 60,
                m["shown"], m["total"] / 60))
    json.dump(dict(assume=ASSUME, work=work, rows=out), open(os.path.join(HERE, "runs", "sim_modes.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
