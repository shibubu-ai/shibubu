"""W5 の前に、モデルを回さずに数える (SPEC 12.11 の 1 段目)。

AppWorld のお手本の解が呼ぶ API の並びが、
  - 同じ場面の変形の間 (「同じ種類の用事の 2 回目」)
  - 別の場面の間 (「初めての用事」)
でどれだけ重なるかを数える。数字だけを出し、用事の文面や解は出さない。

重なりの数え方:
  呼び出しを「アプリ.API 名 (方式)」に直し (URL の中の番号は消す)、続けて同じものは 1 つにまとめる。
  用事 B の n 個続きの並び (n-gram) のうち、手元の倉庫 (他の用事の並び) に同じ並びがある割合。
  決まりきった前置き (supervisor、ログイン、api_docs) を含む場合と除く場合の両方を出す。
"""
import argparse
import re
import statistics as st
from collections import defaultdict

from appworld import load_task_ids
from appworld.task import Task

BOILER = re.compile(r"^(get|post) /supervisor|/auth/token|^get /api_docs")


def steps_of(tid, drop_boiler):
    t = Task.load(task_id=tid, load_ground_truth=True, ground_truth_mode="full")
    out = []
    for c in t.ground_truth.api_calls or []:
        s = "%s %s" % (c["method"], re.sub(r"/\d+", "/{n}", c["url"]))
        if drop_boiler and BOILER.search(s):
            continue
        if not out or out[-1] != s:
            out.append(s)
    return out


def grams(seq, n):
    return {tuple(seq[i:i + n]) for i in range(len(seq) - n + 1)} if len(seq) >= n else ({tuple(seq)} if seq else set())


def cover(target, lib, n):
    g = grams(target, n)
    if not g:
        return None
    pool = set()
    for s in lib:
        pool |= grams(s, n)
    return len(g & pool) / len(g)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train"])
    a = p.parse_args()
    ids = [i for s in a.splits for i in load_task_ids(s)]
    for drop in (False, True):
        seqs = {i: steps_of(i, drop) for i in ids}
        by_scen = defaultdict(list)
        for i in ids:
            by_scen[i.split("_")[0]].append(i)
        print("\n## %s (%s、用事 %d、場面 %d)" % ("前置きを除く" if drop else "前置きを含む", "+".join(a.splits), len(ids), len(by_scen)))
        print("| n | 同じ場面の別の変形から (中央値 / 平均) | 別の場面すべてから (中央値 / 平均) | 別の場面 1 つから (平均) |")
        print("|---|---|---|---|")
        for n in (1, 2, 3, 5):
            same, other, one = [], [], []
            for i in ids:
                sc = i.split("_")[0]
                sib = [seqs[j] for j in by_scen[sc] if j != i]
                oth = [seqs[j] for j in ids if j.split("_")[0] != sc]
                c1, c2 = cover(seqs[i], sib, n), cover(seqs[i], oth, n)
                if c1 is not None:
                    same.append(c1)
                if c2 is not None:
                    other.append(c2)
                for j in ids:
                    if j.split("_")[0] != sc and j.endswith("_1"):
                        c3 = cover(seqs[i], [seqs[j]], n)
                        if c3 is not None:
                            one.append(c3)
            f = lambda v: "%.0f%% / %.0f%%" % (100 * st.median(v), 100 * st.mean(v))
            print("| %d | %s | %s | %.1f%% |" % (n, f(same), f(other), 100 * st.mean(one)))
        lens = [len(s) for s in seqs.values()]
        print("\n並びの長さ (続けて同じものをまとめた後): 中央値 %d、最大 %d" % (st.median(lens), max(lens)))


if __name__ == "__main__":
    main()
