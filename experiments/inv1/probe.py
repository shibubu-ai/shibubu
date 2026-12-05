"""I1/I2 の集計。探り針 (ロジスティック回帰) は dev だけで作り (層と強さも dev の 5 分割で選ぶ)、test で測る。

python3 experiments/inv1/probe.py experiments/inv1/out/gen.jsonl experiments/inv1/out/feats.npz experiments/inv1/out/probe.json
"""
import json, os, sys, collections
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import tasks

rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l); rows[(r["id"], r["rep"])] = r
d = np.load(sys.argv[2])
keys = list(zip(d["ids"].tolist(), d["reps"].tolist()))
seen = tasks.seen_ids()
R = [rows[k] for k in keys]
y = np.array([r["ok"] for r in R], dtype=int)
split = np.array([r["split"] for r in R])
qid = np.array([r["id"] for r in R])
rep = np.array([r["rep"] for r in R])
sub = np.array([r["sub"] for r in R])
keep_test = np.array([(s == "test" and i not in seen) for s, i in zip(split, qid)])
dev, test = split == "dev", keep_test
layers = d["layers"].tolist()
lp = d["lp"]
rng = np.random.default_rng(0)


def auc_ci(yt, s, n=1000):
    a = roc_auc_score(yt, s)
    bs = []
    for _ in range(n):
        i = rng.integers(0, len(yt), len(yt))
        if yt[i].min() == yt[i].max():
            continue
        bs.append(roc_auc_score(yt[i], s[i]))
    return round(a, 3), [round(float(np.percentile(bs, 2.5)), 3), round(float(np.percentile(bs, 97.5)), 3)]


def fit_select(X, mask):
    """dev の中で、層と C を 5 分割 (問題 id でまとめる) で選ぶ。"""
    best = None
    gkf = GroupKFold(n_splits=5)
    idx = np.where(mask)[0]
    for li in range(X.shape[1]):
        for C in (0.001, 0.01, 0.1):
            ss = []
            for tr, va in gkf.split(idx, groups=qid[idx]):
                m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
                m.fit(X[idx[tr], li].astype(np.float32), y[idx[tr]])
                ss.append(roc_auc_score(y[idx[va]], m.predict_proba(X[idx[va], li].astype(np.float32))[:, 1]))
            s = float(np.mean(ss))
            if best is None or s > best[0]:
                best = (s, li, C)
    s, li, C = best
    m = make_pipeline(StandardScaler(), LogisticRegression(C=C, max_iter=2000))
    m.fit(X[idx, li].astype(np.float32), y[idx])
    return m, li, C, s


res = {"n_rows": len(R), "n_dev_rows": int(dev.sum()), "n_test_rows": int(test.sum()),
       "dev_acc_greedy": float(y[dev & (rep == 0)].mean()), "test_acc_greedy": float(y[test & (rep == 0)].mean())}

# I1: 書いた後の隠れ状態
m1, l1, C1, cv1 = fit_select(d["post"], dev)
s_post = m1.predict_proba(d["post"][:, l1].astype(np.float32))[:, 1]
res["I1"] = {"layer": layers[l1], "C": C1, "dev_cv_auc": round(cv1, 3), "test_auc": auc_ci(y[test], s_post[test]),
             "baseline_lp_mean_test_auc": auc_ci(y[test], lp[test, 0]), "baseline_lp_min_test_auc": auc_ci(y[test], lp[test, 1])}
# I2: 書く前の隠れ状態 (貪欲の行だけで、貪欲が当たるかを当てる)
g = rep == 0
m2, l2, C2, cv2 = fit_select(d["pre"], dev & g)
s_pre = m2.predict_proba(d["pre"][:, l2].astype(np.float32))[:, 1]
res["I2"] = {"layer": layers[l2], "C": C2, "dev_cv_auc": round(cv2, 3), "test_auc": auc_ci(y[test & g], s_pre[test & g])}

# 分類ごとの AUC (test)
res["I1_by_subset"] = {}
for s in sorted(set(sub)):
    mk = test & (sub == s)
    if len(set(y[mk])) == 2:
        res["I1_by_subset"][s] = {"n": int(mk.sum()), "auc": round(roc_auc_score(y[mk], s_post[mk]), 3),
                                  "lp_auc": round(roc_auc_score(y[mk], lp[mk, 0]), 3), "acc": round(float(y[mk].mean()), 3)}

# 選び方 (test の問題ごと。候補 = 貪欲 + 温度 0.7 の 3 回)
byq = collections.defaultdict(dict)
for i in np.where(test)[0]:
    byq[qid[i]][int(rep[i])] = i


def canon(r):
    return json.dumps(r["calls"], sort_keys=True)


def policy(choose):
    c = 0
    for q, m in byq.items():
        if 0 not in m:
            continue
        c += y[choose(m)]
    return c


nq = sum(1 for m in byq.values() if 0 in m)
pol = {}
pol["greedy"] = policy(lambda m: m[0])
pol["probe_rerank"] = policy(lambda m: max(m.values(), key=lambda i: (s_post[i], -rep[i])))
pol["lp_rerank"] = policy(lambda m: max(m.values(), key=lambda i: (lp[i, 0], -rep[i])))


def vote(m):
    cnt = collections.Counter(canon(R[i]) for i in m.values())
    top = max(cnt.values())
    cands = [i for i in m.values() if cnt[canon(R[i])] == top]
    return m[0] if m[0] in cands else min(cands, key=lambda i: rep[i])


def vote_probe(m):
    # 多数決の票に探り針の見込みを重みとして足す
    sc = collections.defaultdict(float)
    for i in m.values():
        sc[canon(R[i])] += s_post[i]
    best = max(sc, key=sc.get)
    return [i for i in m.values() if canon(R[i]) == best][0]


pol["vote"] = policy(vote)
pol["vote_probe"] = policy(vote_probe)
pol["oracle_any"] = policy(lambda m: max(m.values(), key=lambda i: y[i]))

# 必要なときだけ書き直す: 貪欲の見込みが閾値より低いときだけ候補を作って選ぶ。閾値は dev で決める
dq = collections.defaultdict(dict)
for i in np.where(dev)[0]:
    dq[qid[i]][int(rep[i])] = i


def selective(qs, thr):
    c, extra = 0, 0
    for q, m in qs.items():
        if 0 not in m:
            continue
        if s_post[m[0]] >= thr:
            c += y[m[0]]
        else:
            extra += 1
            c += y[max(m.values(), key=lambda i: (s_post[i], -rep[i]))]
    return c, extra


best = max(((selective(dq, t)[0], -selective(dq, t)[1], t) for t in np.linspace(0.05, 0.95, 19)))
thr = best[2]
c, extra = selective(byq, thr)
pol["selective_probe"] = c
res["selective"] = {"thr_from_dev": round(float(thr), 2), "test_questions_resampled": extra}

res["policies_test"] = {k: {"correct": int(v), "n": nq, "acc": round(v / nq, 4), "wilson95": [round(x, 4) for x in tasks.wilson(int(v), nq)]} for k, v in pol.items()}
# 貪欲との対の差 (勝ち/負け)
def pair(choose):
    w = l = 0
    for q, m in byq.items():
        if 0 not in m:
            continue
        a, b = y[m[0]], y[choose(m)]
        w += (b > a); l += (b < a)
    return {"win": int(w), "lose": int(l)}
res["paired_vs_greedy"] = {"probe_rerank": pair(lambda m: max(m.values(), key=lambda i: (s_post[i], -rep[i]))),
                           "vote": pair(vote), "lp_rerank": pair(lambda m: max(m.values(), key=lambda i: (lp[i, 0], -rep[i])))}
json.dump(res, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
