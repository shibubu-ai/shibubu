"""会話の種類ごとに、専門家の選ばれ方がどれだけ偏るかを測る (模擬ではなく記録そのものの統計)。
  - top25: 会話の中で、層ごとに上位 25% (32 個) の専門家が選ばれた回数の割合 (偏りが強いほど高い)
  - win_uniq: 128 トークンの窓で、層ごとに使われた専門家の数 (少ないほど作業セットが小さい)
  - self_vs_other: 会話の前半の上位 32 個で後半をどれだけ覆うか (自分) と、他の会話の上位 32 個での覆い (他人)
幅: 層を単位にしたブートストラップ (2000 回) の 95% 幅。
  python3 analyze_skew.py TRACE_DIR name...
"""
import sys, json
import numpy as np
d, names = sys.argv[1], sys.argv[2:]
L, K, E, C = 48, 8, 128, 32
rng = np.random.default_rng(0)
def load(n): return np.fromfile(f'{d}/{n}.topk', np.uint16).reshape(-1, L, K)
def ci(per_layer):
    b = [per_layer[rng.integers(0, L, L)].mean() for _ in range(2000)]
    return [round(float(per_layer.mean()), 4), round(float(np.percentile(b, 2.5)), 4), round(float(np.percentile(b, 97.5)), 4)]
def counts(t): 
    c = np.zeros((L, E)); 
    for l in range(L): c[l] = np.bincount(t[:, l].ravel(), minlength=E)
    return c
def cover(top_from, t):
    c = counts(t); out = np.zeros(L)
    for l in range(L):
        top = np.argsort(-top_from[l])[:C]; out[l] = c[l, top].sum() / c[l].sum()
    return out
data = {n: load(n) for n in names}
res = {}
for n, t in data.items():
    T = len(t); c = counts(t)
    top25 = np.array([np.sort(c[l])[::-1][:C].sum() / c[l].sum() for l in range(L)])
    wu = np.array([np.mean([len(np.unique(t[i:i + 128, l])) for i in range(0, T - 127, 128)]) for l in range(L)])
    h = T // 2
    selfc = cover(counts(t[:h]), t[h:])
    other = sum(counts(data[m]) for m in names if m != n)
    otherc = cover(other, t[h:])
    res[n] = {'tokens': T, 'top25': ci(top25), 'win_uniq': ci(wu), 'self_cover': ci(selfc), 'other_cover': ci(otherc)}
    print(n, json.dumps(res[n]), flush=True)
json.dump(res, open(f'{d}/skew.json', 'w'), indent=1)
