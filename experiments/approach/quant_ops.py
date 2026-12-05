"""SPEC 20.5 の Z0（操作の量子化）の数え。モデルなし。cross_reuse.py --seqs で書いた列から数える。

  python <repo>/experiments/approach/quant_ops.py seqs.json --out z.json

Z1 操作の符号帳: train のお手本の呼び出しの列（API の名前。api_docs と complete_task は除く）で、
   次の操作のエントロピー H(X)、前の 1 つが分かっているとき H(X|前1)、前の 2 つのとき H(X|前2)（ビット、呼び出しの重み）。
   列の始めは「始まり」の記号を前に置く。呼び出しの 90%、99% を覆うのに要る操作（API）の数。
   参考に、train の表で dev を読んだとき、前の 1 つと次の組が train に無かった割合。
Z2 操作の粒: よく出る並び（長さ 2〜6）の出現回数の上位 20 個で、呼び出しの何割を覆えるか（覆う = どれかの並びの出現の中に入る）。
   raw（そのまま）と collapsed（同じ API が続く所を 1 つに）の両方。上位の並びは名前の列だけ出す。
Z3 書き込みの割合: API の説明の method が GET 以外の呼び出し（ログインの auth/token を除く）。
"""
import argparse
import json
import math
from collections import Counter, defaultdict


def H(counter):
    n = sum(counter.values())
    return -sum(c / n * math.log2(c / n) for c in counter.values() if c)


def cond_H(pairs):
    by = defaultdict(Counter)
    for ctx, x in pairs:
        by[ctx][x] += 1
    n = sum(sum(c.values()) for c in by.values())
    return sum(sum(c.values()) / n * H(c) for c in by.values())


def collapse(s):
    out = []
    for x in s:
        if not out or out[-1] != x:
            out.append(x)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("seqs")
    ap.add_argument("--out", default="z.json")
    a = ap.parse_args()
    S = json.load(open(a.seqs))
    tr = [[c[0] for c in v["seq"]] for t, v in sorted(S.items()) if v["split"] == "train"]
    dv = [[c[0] for c in v["seq"]] for t, v in sorted(S.items()) if v["split"] == "dev"]
    res = {}

    allx = Counter(x for s in tr for x in s)
    p1 = [((["<s>"] + s)[i],) + () and ((["<s>"] + s)[i], s[i]) for s in tr for i in range(len(s))]
    p1 = [(("<s>",) if i == 0 else (s[i - 1],), s[i]) for s in tr for i in range(len(s))]
    p2 = [(tuple((["<s>", "<s>"] + s)[i:i + 2]), s[i]) for s in tr for i in range(len(s))]
    n = sum(allx.values())
    cum, k90, k99 = 0, None, None
    for i, (_, c) in enumerate(allx.most_common(), 1):
        cum += c
        if k90 is None and cum >= 0.9 * n:
            k90 = i
        if k99 is None and cum >= 0.99 * n:
            k99 = i
    seen1 = {(ctx, x) for ctx, x in p1}
    dv1 = [(("<s>",) if i == 0 else (s[i - 1],), s[i]) for s in dv for i in range(len(s))]
    res["Z1"] = dict(calls=n, ops=len(allx), H=round(H(allx), 3), H_given_prev1=round(cond_H(p1), 3),
                     H_given_prev2=round(cond_H(p2), 3), ops_for_90pct=k90, ops_for_99pct=k99,
                     dev_unseen_pair=round(sum(1 for p in dv1 if p not in seen1) / len(dv1), 4))
    # 同じ API の連続（めくり）を 1 つにした列でも
    trc = [collapse(s) for s in tr]
    p1c = [(("<s>",) if i == 0 else (s[i - 1],), s[i]) for s in trc for i in range(len(s))]
    res["Z1"]["H_given_prev1_collapsed"] = round(cond_H(p1c), 3)

    for mode, seqs in (("raw", tr), ("collapsed", trc)):
        cnt = Counter()
        for s in seqs:
            for L in range(2, 7):
                for i in range(len(s) - L + 1):
                    cnt[tuple(s[i:i + L])] += 1
        top = [g for g, _ in cnt.most_common(20)]
        topset = set(top)
        tot = cov = 0
        for s in seqs:
            c = [False] * len(s)
            for L in range(2, 7):
                for i in range(len(s) - L + 1):
                    if tuple(s[i:i + L]) in topset:
                        for j in range(i, i + L):
                            c[j] = True
            tot += len(s)
            cov += sum(c)
        res[f"Z2_{mode}"] = dict(covered=round(cov / tot, 4), top20=[[" > ".join(g), cnt[g]] for g in top[:20]])

    calls = [c for v in S.values() if v["split"] == "train" for c in v["seq"]]
    w = sum(1 for c in calls if len(c) > 2 and c[2] != "GET" and not c[0].endswith(".login"))
    res["Z3"] = dict(calls=len(calls), write_share=round(w / len(calls), 4))
    json.dump(res, open(a.out, "w"), indent=1)
    print(json.dumps(res["Z1"]), json.dumps(res["Z3"]))
    for m in ("raw", "collapsed"):
        print(m, res[f"Z2_{m}"]["covered"], res[f"Z2_{m}"]["top20"][:5])


if __name__ == "__main__":
    main()
