"""spec 2 の頼み: 「2 本目以降は、1 本目の申告の対数確率が低いときだけ回す」形（適応的な本数）を、2 組目の記録で数える（モデルなし）。
しきい値は I10 の train 43 件だけで先に決める: 正しい申告をすべて通す最大のしきい値（= 正しい申告の申告の行の対数確率の最小の最小）。
2 組目には当てるだけ。1 本目が「申告あり、かつしきい値以上」なら、その本で止める。そうでなければ残りの本を全部回し、(ii) 門で外れの一番少ない本のうち対数確率が一番高い本を選ぶ。
種の順は 1,2,3,4 を主とし、24 通りの順の平均も出す。
"""
import itertools, json, sys
tr = [json.loads(l) for l in open("experiments/inv10/results/claims_train43.jsonl")]
thr = min(r["claim_lp_min"] for r in tr if r["called_complete"] and r["finished"] and r["claim_lp_min"] is not None)
d = json.load(open("experiments/inv10/results/select4_easy12b.json"))["rows"]
seeds = ["1", "2", "3", "4"]


def run(order):
    ok = n = 0
    for t, r in d.items():
        first = order[0]
        lp = r["lp"][first]
        if lp is not None and lp >= thr:
            ok += r["passed"][first]; n += 1; continue
        best = min(r["fails"][s] for s in order)
        top = [s for s in order if r["fails"][s] == best]
        pick = max(top, key=lambda s: (r["lp"][s] if r["lp"][s] is not None else -1e9, -int(s)))
        ok += r["passed"][pick]; n += len(order)
    return ok, n


main = run(seeds)
perm = [run(list(p)) for p in itertools.permutations(seeds)]
one = [sum(r["passed"][s] for r in d.values()) for s in seeds]
res = {"thr_from_train43": thr, "adaptive_order_1234": {"pass": main[0], "runs": main[1], "of": len(d) * 4},
       "adaptive_mean_24_orders": {"pass": round(sum(p[0] for p in perm) / 24, 2), "runs": round(sum(p[1] for p in perm) / 24, 1)},
       "one_run_each_seed": one, "one_run_mean": sum(one) / 4, "all_four_ii": 4,
       "first_run_accepted_by_threshold": sum(1 for r in d.values() if r["lp"]["1"] is not None and r["lp"]["1"] >= thr)}
print(json.dumps(res, ensure_ascii=False, indent=1))
json.dump(res, open("experiments/inv10/results/adaptive_easy12b.json", "w"), ensure_ascii=False, indent=1)
