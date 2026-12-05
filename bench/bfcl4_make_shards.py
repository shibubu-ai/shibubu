"""BFCL-V4 の枚の一覧を作り、10 箱 (runner 29〜38) に重さで割り振る。出力: bench/bfcl4_assign.md、各枚の id の表 (--write-ids <dir>)。

  python3 bench/bfcl4_make_shards.py [--write-ids DIR]     (~/w/bfclv4/venv の bfcl_eval のデータを読む)
枚 = (腕, 区分、id の範囲)。重さは時間の見込み (時間)。割り振りは重い順に、いちばん軽い箱へ。web_search は回さない。
"""
import argparse, glob, json, os, sys
D = glob.glob(os.path.expanduser("~/w/bfclv4/venv/lib/python*/site-packages/bfcl_eval/data"))[0]
def ids(cat):
    cat = "memory" if cat.startswith("memory_") else cat  # 3 つの手段 (kv、vector、rec_sum) が同じ 155 問を使う
    return [json.loads(l)["id"] for l in open("%s/BFCL_v4_%s.json" % (D, cat)) if l.strip()]
def split(cat, k): xs = ids(cat); n = -(-len(xs) // k); return [xs[i:i + n] for i in range(0, len(xs), n)]
# 1 件あたりの時間 (秒、plain / guided_seam2): 非 live は 87 問の実測 (12〜28 秒 / 12〜24 秒) から、残りは見込み
SEC = {"simple_python": (18, 12), "simple_java": (20, 14), "simple_javascript": (20, 14), "multiple": (13, 12), "parallel": (25, 20), "parallel_multiple": (28, 24),
       "irrelevance": (15, 3), "live_irrelevance": (15, 3), "live_simple": (25, 18), "live_parallel": (40, 30), "live_parallel_multiple": (50, 40), "live_relevance": (15, 10),
       "live_multiple": (30, 22), "multi_turn_base": (240, None), "multi_turn_miss_func": (240, None), "multi_turn_miss_param": (240, None),
       "multi_turn_long_context": (400, None), "memory_kv": (600, None), "memory_vector": (600, None), "memory_rec_sum": (600, None)}
GROUPS = [("simple_python", 1), ("simple_java", 1), ("simple_javascript", 1), ("multiple", 1), ("parallel", 1), ("parallel_multiple", 1), ("irrelevance", 1),
          ("live_irrelevance", 4), ("live_simple", 1), ("live_parallel", 1), ("live_parallel_multiple", 1), ("live_relevance", 1), ("live_multiple", 5),
          ("multi_turn_base", 8), ("multi_turn_miss_func", 8), ("multi_turn_miss_param", 8), ("multi_turn_long_context", 8),
          ("memory_kv", 1), ("memory_vector", 1), ("memory_rec_sum", 1)]
def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--write-ids"); a = ap.parse_args()
    shards = []
    for cat, k in GROUPS:
        for part, xs in enumerate(split(cat, k)):
            for arm, s in zip(("plain", "guided_seam2"), SEC[cat]):
                if s: shards.append(dict(arm=arm, cat=cat, part=part, n=len(xs), hours=round(len(xs) * s / 3600, 2), ids=xs))
    shards.sort(key=lambda s: -s["hours"])
    load = [0.0] * 10
    for i, s in enumerate(shards):
        r = min(range(10), key=lambda j: load[j]); load[r] += s["hours"]; s["runner"] = 29 + r
    shards.sort(key=lambda s: (s["runner"], -s["hours"]))
    for i, s in enumerate(shards): s["no"] = "S%02d" % i
    out = ["# BFCL-V4 の割り当て (bfcl4_make_shards.py が作る。runner 29〜38、重い順に最も軽い箱へ)\n",
           "各 runner は自分の行を上から順に、`bash bench/bfcl4_run_shard.sh <腕> <枚> <区分> <idsの json>` で回す (ids の json は `--write-ids DIR` で出る DIR/<枚>.json。区分全部の枚は `-`)。",
           "plain と guided_seam2 は同じ箱で 1 本ずつ。腕は直さない。結果は枚ごとの score/ の中の csv と result/ を bench/results/bfcl4/<枚>/ に入れて PR。\n",
           "箱ごとの合計 (時間): " + ", ".join("runner %d: %.1f" % (29 + j, load[j]) for j in range(10)) + "\n",
           "| 枚 | runner | 腕 | 区分 | 件数 | id の範囲 | 見込み (時間) |", "|---|---|---|---|---|---|---|"]
    for s in shards:
        out.append("| %s | %d | %s | %s | %d | %s〜%s | %.1f |" % (s["no"], s["runner"], s["arm"], s["cat"], s["n"], s["ids"][0], s["ids"][-1], s["hours"]))
        if a.write_ids:
            os.makedirs(a.write_ids, exist_ok=True)
            json.dump({s["cat"]: s["ids"]}, open("%s/%s.json" % (a.write_ids, s["no"]), "w"))
    open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "bfcl4_assign.md"), "w").write("\n".join(out) + "\n")
    print("\n".join(out[3:4]), len(shards), "枚")
main()
