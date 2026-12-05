"""重ねる段の結果をまとめる。同じ用事・同じ遅さの O0 (cut なし) を基準に、時間の比を出す。

使い方: python3 summarize.py run1.jsonl run2.jsonl ...   (overlap_run.py の --out)
比の 95% の幅は、用事を単位にしたブートストラップ (2,000 回)。用事が少ないので幅は広い。
"""
import json
import random
import sys
from collections import defaultdict


def boot(pairs, n=2000):
    """pairs: [(base, x)]。合計の比 x/base の 95% の幅。"""
    rnd = random.Random(0)
    vals = []
    for _ in range(n):
        s = [rnd.choice(pairs) for _ in pairs]
        b = sum(p[0] for p in s)
        vals.append(sum(p[1] for p in s) / b if b else 1.0)
    vals.sort()
    return vals[int(0.025 * n)], vals[int(0.975 * n)]


def main():
    rows = []
    for path in sys.argv[1:]:
        rows += [json.loads(l) for l in open(path) if l.strip()]
    rows = [r for r in rows if not r.get("diverged")]
    key = lambda r: (r["latency"], r.get("speed", 1.0))
    base = {(r["id"],) + key(r): r for r in rows if r["overlap"] == 0 and not r["cut"]}
    groups = defaultdict(list)
    for r in rows:
        groups[key(r) + (r["overlap"], r["cut"])].append(r)
    print("| 遅さ L (秒) | 書く速さ | 段 | cut | 用事 | 合計時間 (秒) | O0 との比 | 95% の幅 | 道具の待ち (秒) | モデルが空いた (秒) | 先に呼んだ | 使われた | 捨てた割合 | 出力が O0 と同じ |")
    print("|---|---|---|---|---|---|---|---|---|---|---|---|---|---|")
    for g in sorted(groups):
        L, speed, ov, cut = g
        rs = groups[g]
        pairs = [(base[(r["id"], L, speed)]["seconds"], r["seconds"]) for r in rs if (r["id"], L, speed) in base]
        same = sum(1 for r in rs if (r["id"], L, speed) in base and base[(r["id"], L, speed)]["out_hash"] == r["out_hash"])
        tot = sum(r["seconds"] for r in rs)
        ratio = sum(p[1] for p in pairs) / sum(p[0] for p in pairs) if pairs else float("nan")
        lo, hi = boot(pairs) if len(pairs) > 1 else (float("nan"), float("nan"))
        sc, sh = sum(r["spec_calls"] for r in rs), sum(r["spec_hits"] for r in rs)
        waste = "%.0f%%" % (100 * (sc - min(sh, sc)) / sc) if sc else "-"
        print("| %g | ×%g | O%d | %s | %d | %.0f | %.3f | %.3f〜%.3f | %.0f | %.0f | %d | %d | %s | %d/%d |" % (
            L, speed, ov, "あり" if cut else "", len(rs), tot, ratio, lo, hi,
            sum(r["tool_wait_s"] for r in rs), sum(r["exec_s"] for r in rs), sc, sh, waste, same, len(rs)))


if __name__ == "__main__":
    main()
