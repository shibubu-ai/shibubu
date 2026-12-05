"""設定を変えたとき、測り直す対象を出す (規則 24)。
  python3 -m bench.meter.affected [<設定名>] [--old-hash H] [--check]
meter の記録 (bench/results/meter/*.jsonl) のうち、run のハッシュが main の現在の設定と違う (互換の登録なし)、または設定の不一致の枚を
(結果表の枚 = run、分類、腕、件の id、理由) で出す。旧い記録 (計測器より前、設定のハッシュなし) は records.csv から「ハッシュ未記録」として別に数える。
--check: 1 つでもあれば終了コード 1 (取り込み・マージ前の検査)。--old-hash: そのハッシュで回した枚だけ。"""
import csv, glob, json, os, sys

from . import config as K
from .meter import REPO


def scan(only=None, old_hash=None):
    res = []
    for f in sorted(glob.glob(os.path.join(REPO, "bench", "results", "meter", "*.jsonl"))):
        with open(f) as fh:
            ev = [json.loads(l) for l in fh if l.strip()]
        heads = [e for e in ev if e["type"] == "run"]
        if not heads: continue
        h = heads[0]
        if only and h.get("config") != only: continue
        if old_hash and h.get("config_hash") != old_hash: continue
        ok, why = K.status(h)
        if ok is True: continue
        ids = sorted({e["task"] for e in ev if e["type"] == "task"})
        res.append({"run": h["run"], "config": h.get("config"), "category": h.get("config_category", ""), "arm": h["arm"], "hash": h.get("config_hash"),
                    "ids": ids, "why": why})
    return res


def legacy_unhashed(only=None):
    p = os.path.join(REPO, "bench", "records", "records.csv")
    if not os.path.exists(p): return {}
    out = {}
    for name in ([only] if only else [os.path.basename(x)[:-5] for x in glob.glob(os.path.join(K.DIR, "*.json"))]):
        pre = K.load(name).get("records_bench_prefix", "")
        with open(p) as fh:
            n = sum(1 for r in csv.DictReader(fh) if pre and r["ベンチ"].startswith(pre) and "meter/" not in r["出どころ"] and not r["ベンチ"].startswith("(公開値)") and r["日付(UTC)"] != "(公開値)")
        out[name] = n
    return out


def main():
    a = sys.argv[1:]
    only = next((x for x in a if not x.startswith("--") and (a.index(x) == 0 or a[a.index(x) - 1] != "--old-hash")), None)
    old = a[a.index("--old-hash") + 1] if "--old-hash" in a else None
    r = scan(only, old)
    for x in r:
        print("測り直し対象: run=%s 設定=%s 分類=%s 腕=%s ハッシュ=%s 件=%d (%s) — %s" % (x["run"], x["config"], x["category"], x["arm"], x["hash"], len(x["ids"]), ",".join(x["ids"][:6]), x["why"]))
    if not r: print("設定がずれた枚はありません")
    for k, n in legacy_unhashed(only).items():
        print("ハッシュ未記録 (計測器より前の記録): %s 向けの行 %d" % (k, n))
    if "--check" in a and r: sys.exit(1)


if __name__ == "__main__":
    main()
