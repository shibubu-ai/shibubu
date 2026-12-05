"""I1 の 2 回目 (test を一度見た後の設計なので、その旨を記録に書く): 探り針の見込みと、書いたトークンの対数確率と、呼び出しの有無を合わせる。
dev の中は問題ごとの 5 分割で探り針を外から当て (cross-fit)、合わせる式も dev だけで作る。"""
import json, sys, collections, numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
from sklearn.model_selection import GroupKFold
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "bench"); import tasks
rows = {}
for l in open(sys.argv[1]):
    r = json.loads(l); rows[(r["id"], r["rep"])] = r
d = np.load(sys.argv[2]); L = list(d["layers"]).index(20)
keys = list(zip(d["ids"].tolist(), d["reps"].tolist())); R = [rows[k] for k in keys]
y = np.array([r["ok"] for r in R], int); qid = np.array([r["id"] for r in R]); rep = np.array([r["rep"] for r in R])
seen = tasks.seen_ids()
dev = np.array([r["split"] == "dev" for r in R]); test = np.array([r["split"] == "test" and r["id"] not in seen for r in R])
X = d["post"][:, L].astype(np.float32); lp = d["lp"]; call = np.array([len(r["calls"]) > 0 for r in R], float)
mk = lambda: make_pipeline(StandardScaler(), LogisticRegression(C=0.01, max_iter=3000))
s = np.zeros(len(R)); di = np.where(dev)[0]
for tr, va in GroupKFold(5).split(di, groups=qid[di]):
    m = mk().fit(X[di[tr]], y[di[tr]]); s[di[va]] = m.predict_proba(X[di[va]])[:, 1]
m = mk().fit(X[di], y[di]); s[test] = m.predict_proba(X[test])[:, 1]
Z = np.c_[s, lp[:, 0], lp[:, 1], np.log1p(lp[:, 2]), call, call * lp[:, 0], call * s]
comb = make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=3000)).fit(Z[dev], y[dev])
c = comb.predict_proba(Z)[:, 1]
out = {"test_auc_combined": round(roc_auc_score(y[test], c[test]), 3), "test_auc_probe": round(roc_auc_score(y[test], s[test]), 3)}
byq = collections.defaultdict(dict)
for i in np.where(test)[0]: byq[qid[i]][int(rep[i])] = i
g = sum(y[m[0]] for m in byq.values()); pick = sum(y[max(m.values(), key=lambda i: (c[i], -rep[i]))] for m in byq.values())
w = sum(y[max(m.values(), key=lambda i: (c[i], -rep[i]))] > y[m[0]] for m in byq.values()); lo = sum(y[max(m.values(), key=lambda i: (c[i], -rep[i]))] < y[m[0]] for m in byq.values())
n = len(byq)
out.update(greedy=[int(g), n, tasks.wilson(int(g), n)], combined_rerank=[int(pick), n, tasks.wilson(int(pick), n)], win=int(w), lose=int(lo))
sub = np.array([r["sub"] for r in R])
out["by_subset_auc"] = {k: round(roc_auc_score(y[test & (sub == k)], c[test & (sub == k)]), 3) for k in sorted(set(sub))}
print(json.dumps(out, ensure_ascii=False)); json.dump(out, open(sys.argv[3], "w"), ensure_ascii=False, indent=1)
