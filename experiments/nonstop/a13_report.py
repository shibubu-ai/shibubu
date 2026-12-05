"""a13_crash.py の行をまとめる。python3 a13_report.py runs/a13/a13.jsonl"""
import json, sys
from math import sqrt


def wilson(k, n, z=1.96):
    if n == 0:
        return (0, 0)
    p = k / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return (round((c - h) / d * 100, 1), round((c + h) / d * 100, 1))


rows = [json.loads(l) for l in open(sys.argv[1]) if l.strip()]
base = [r for r in rows if r["probe_success"]]
print("用事 (書き込みのある train と dev、お手本が通るもの): %d 件" % (len({r['id'] for r in base})))
for kind in ("before", "after"):
    rs = [r for r in base if r["kind"] == kind]
    n = len(rs)
    print("\n## 落ちる所 = %s (%d 件)" % (kind, n))
    for arm in ("naive", "a13", "replay", "replay_q"):
        ok = sum(1 for r in rs if r[arm]["success"])
        dup = sum(r[arm]["dup"] or 0 for r in rs)
        dup_t = sum(1 for r in rs if (r[arm]["dup"] or 0) > 0)
        err = sum(1 for r in rs if r[arm]["exc"])
        sent = sum(r[arm]["sent"] or 0 for r in rs)
        rec = sum(r[arm]["from_record"] or 0 for r in rs)
        amb = sum(r[arm]["ambiguous_sent"] or 0 for r in rs)
        print("%-6s 合格 %d/%d (%s〜%s%%)、二重の書き込み %d 回 (%d 件)、例外で止まった %d 件、送った API %d、記録から返した %d、判定できず送った %d" % (
            (arm, ok, n) + wilson(ok, n) + (dup, dup_t, err, sent, rec, amb)))
    lost = [r["id"] for r in rs if r["naive"]["success"] and not r["a13"]["success"]]
    won = [r["id"] for r in rs if not r["naive"]["success"] and r["a13"]["success"]]
    print("naive で落ちて a13 で通った %d 件、逆 %d 件 %s" % (len(won), len(lost), lost))
    apis = {}
    for r in rs:
        for x in r["naive"]["dup_apis"] or []:
            apis[x] = apis.get(x, 0) + 1
    print("naive で二重になった API:", sorted(apis.items(), key=lambda x: -x[1])[:10])
    if kind == "after":
        dupA = [r["id"] for r in rs if (r["a13"]["dup"] or 0) > 0]
        print("a13 でも二重になった件 (返事を失った書き込み): %d %s" % (len(dupA), dupA[:10]))
W = [r["W"] for r in base if r["kind"] == "before"]
sv = sorted(r["save_s_per_write"] for r in base if r["kind"] == "before")
sb = sorted(r["save_bytes"] for r in base if r["kind"] == "before")
print("\n書き込みの数 (1 件あたり) 中央値 %d、最大 %d。写し 1 回の時間 中央値 %.3f 秒、最大 %.3f 秒。写しの大きさ 中央値 %d バイト、最大 %d" % (
    sorted(W)[len(W) // 2], max(W), sv[len(sv) // 2], sv[-1], sb[len(sb) // 2], sb[-1]))
