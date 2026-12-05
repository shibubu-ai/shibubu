"""I10 の集計: 申告した往復の数字で、正しい申告と違っていた申告を分ける AUC (H22 の落とす条件は 0.7 未満)。"""
import json, sys
from sklearn.metrics import roc_auc_score
sys.path.insert(0, "/home/user/murasaki/bench"); import tasks
rows = [json.loads(l) for l in open(sys.argv[1])]
cl = [r for r in rows if r["called_complete"] and r["steps"]]
print("用事 %d、申告 %d、正しい申告 %d、違っていた申告 %d、申告なし %d" % (len(rows), len(cl), sum(r["finished"] for r in cl),
      sum(not r["finished"] for r in cl), len(rows) - len(cl)))
print("「失敗」と申告した数 %d（うち違っていた %d）" % (sum(r["steps"][-1]["fail_status"] for r in cl), sum(r["steps"][-1]["fail_status"] and not r["finished"] for r in cl)))
y = [int(r["finished"]) for r in cl]
feats = {k: [r["steps"][-1][k] for r in cl] for k in ("lp_mean", "lp_min", "margin_mean", "margin_min", "claim_lp_mean", "claim_lp_min")}
feats["traj_lp_mean"] = [sum(s["lp_mean"] for s in r["steps"] if s["lp_mean"] is not None) / len(r["steps"]) for r in cl]
feats["traj_margin_min"] = [min(s["margin_min"] for s in r["steps"] if s["margin_min"] is not None) for r in cl]
feats["neg_steps"] = [-len(r["steps"]) for r in cl]
if 0 < sum(y) < len(y):
    for k, v in feats.items():
        ok = [(a, b) for a, b in zip(y, v) if b is not None]
        yy, ss = [a for a, _ in ok], [b for _, b in ok]
        auc = roc_auc_score(yy, ss)
        import random
        rnd, bs = random.Random(0), []
        for _ in range(2000):
            i = [rnd.randrange(len(yy)) for _ in yy]
            if 0 < sum(yy[j] for j in i) < len(i):
                bs.append(roc_auc_score([yy[j] for j in i], [ss[j] for j in i]))
        bs.sort()
        print("%-16s AUC %.3f (95%% %.2f-%.2f, n=%d)" % (k, auc, bs[int(.025 * len(bs))], bs[int(.975 * len(bs))], len(ok)))
else:
    print("正しい申告か違っていた申告のどちらかが 0 件で、AUC は出せない")
