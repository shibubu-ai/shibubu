"""効かなかったとき、理論が悪いのか方法が悪いのかを識別する。 python3 -m bench.meter.diagnose <run.jsonl> [--base <plain の run.jsonl>]
結果に「方法の疑い: あり/なし と根拠」を付ける。疑いが 1 つでも残る間は「理論が悪い」と判定しない (判定保留)。
分類は 5 つ (SPEC 0.6 規則 22 / 19.12): 理論 / 方法 / 件数 / 床 / 不明 (+ 効いた)。報告は (a) 分類 (b) 根拠 (c) 測り直す価値。
疑い (強 = 仕組みか測り方が壊れていた可能性、弱 = 差を識別できない/比べ方がずれる):
 強1 仕組みが発火したか (h20d は巻き戻し 0 回だった)   強2 出力の解析が正しいか (Llama の parallel 0% は 1 呼び出ししか拾っていなかった)
 強3 腕の形が問題に合うか (1 往復 1 呼び出しの腕で、複数呼び出しが要る問題)
 弱4 件数で差が検出できるか (12 件の幅)  弱5 床・天井  弱6 時間切れ・無効の割合  弱7 公式条件とのずれ
宣言は Meter(diagnose={...}) の run 行から読む。宣言が無い項目は「確かめられない」= 疑いあり (黙って通さない)。"""
import json, sys

from .stats import wilson


def _load(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def _last_tasks(ev):
    by = {}
    for e in ev:
        if e["type"] == "task": by[e["task"]] = e
    return list(by.values())


def diagnose(path, base_path=None):
    ev = _load(path); head = [e for e in ev if e["type"] == "run"][0]
    d = head.get("diagnose") or {}
    ts = [t for t in _last_tasks(ev) if t["valid"]]
    all_ts = _last_tasks(ev)
    n, k = len(ts), sum(1 for t in ts if t["passed"])
    lo, hi = wilson(k, n) if n else (0, 100)
    strong, weak, ok = [], [], []   # weak は (分類, 文)
    ex = lambda t, key: (t.get("extra") or {}).get(key)

    # 強0 設定の不一致 (規則 24。方法の中の項目)
    from . import config as K
    cok, creason = K.status(head)
    if cok is False: strong.append(creason)
    elif cok is None: weak.append(("方法", creason + " (設定の不一致を検出できない)"))
    else: ok.append("設定は main と一致 (%s)" % head.get("config_hash"))
    # 強1 発火
    m = d.get("mechanism")
    if not m:
        strong.append("仕組みの発火を数える宣言が無い (mechanism)。発火したか確かめられない")
    else:
        c = m["counter"]
        fired = sum(1 for t in ts if (t["rewinds"] if c == "rewinds" else (ex(t, c) or 0)) > 0)
        need = m.get("min_fraction", 0.3)
        if n and fired / n < need:
            strong.append("仕組み %s が発火した件は %d/%d (見込み %.0f%% 以上)。効かなかったのでなく働いていない可能性" % (m["name"], fired, n, 100 * need))
        else:
            ok.append("発火 %s %d/%d" % (m["name"], fired, n))
    # 強2 解析
    perr = sum((ex(t, "parse_errors") or 0) for t in ts)
    if d.get("parse_validated") is not True:
        strong.append("出力の解析を公式のお手本の答えで確かめていない (parse_validated)")
    elif perr:
        strong.append("解析の失敗が %d 回" % perr)
    else:
        ok.append("解析はお手本で確認済み")
    if n >= 5 and k == 0:
        strong.append("全滅 0/%d。解析や書式の不具合の典型 (お手本を同じ解析に通して通ることを先に確認)" % n)
    # 強3 腕の形
    cpt = d.get("arm_calls_per_turn")
    if cpt == 1 and n:
        par = sum(1 for t in ts if ex(t, "needs_parallel"))
        if any(ex(t, "needs_parallel") is None for t in ts):
            strong.append("1 往復 1 呼び出しの腕だが、各件が複数呼び出しを要るかの記録 (needs_parallel) が無い")
        elif par / n > 0.2:
            strong.append("1 往復 1 呼び出しの腕なのに、複数呼び出しが要る件が %d/%d" % (par, n))
        else:
            ok.append("腕の形は問題に合う")
    elif cpt is None:
        strong.append("腕が 1 往復に出せる呼び出し数 (arm_calls_per_turn) が未宣言")
    # 弱4 検出力
    exd = d.get("expected_diff", 0.2)
    half = (hi - lo) / 200 if n else 1
    if n == 0 or half > exd:
        weak.append(("件数", "件数 %d: 95%% の幅が ±%.0f 点で、見込みの差 %.0f 点を識別できない" % (n, 100 * half, 100 * exd)))
    else:
        ok.append("件数 %d で幅 ±%.0f 点" % (n, 100 * half))
    # 弱5 床・天井
    if n and (hi <= 15 or lo >= 85):
        weak.append(("床", "床・天井: %d/%d (幅 %.0f〜%.0f%%)。腕の差が出る余地が無い" % (k, n, lo, hi)))
    # 弱6 無効・時間切れ
    inv = len(all_ts) - n
    cut = sum(1 for t in ts if t.get("stop") in ("timeout", "turn_cap", "killed", "limit"))
    if all_ts and inv / len(all_ts) > 0.1: weak.append(("方法", "無効が %d/%d" % (inv, len(all_ts))))
    if n and cut / n > 0.3: weak.append(("方法", "時間切れ・往復上限で止まった件が %d/%d" % (cut, n)))
    # 弱7 公式条件とのずれ
    for dv in d.get("deviations") or []:
        weak.append(("方法", "公式条件とのずれ: " + dv))
    if "deviations" not in d:
        weak.append(("方法", "公式条件とのずれの有無が未宣言 (deviations)"))

    # 比較と分類 (SPEC 0.6 規則 22 / 19.12): 理論 / 方法 / 件数 / 床 / 不明 の 5 つ
    base = None
    if base_path:
        bts = [t for t in _last_tasks(_load(base_path)) if t["valid"]]
        bk = sum(1 for t in bts if t["passed"]); bl, bh = wilson(bk, len(bts)); base = (bk, len(bts), bl, bh)
        if len(bts) and (bk <= 1 or bk / len(bts) > 0.9):  # plain が 0〜1 件、または 9 割超
            weak.append(("床", "床・天井: plain が %d/%d" % (bk, len(bts))))
    cat_of = lambda c: [x for x in reasons_t if x[0] == c]
    reasons_t = [("方法", x) for x in strong] + weak
    cats = {c for c, _ in reasons_t}
    reversed_dir = fired_ok = False
    cmp_txt = ""
    if base:
        bk, bn, bl, bh = base
        overlap = not (lo > bh or hi < bl)
        reversed_dir = n > 0 and k / n < bk / max(1, bn)
        up = n > 0 and not overlap and k / n > bk / max(1, bn)
        cmp_txt = "plain %d/%d (%s〜%s%%) に対し %d/%d (%s〜%s%%)" % (bk, bn, bl, bh, k, n, lo, hi)
        fired_ok = bool(m) and any(x.startswith("発火") for x in ok)
        if overlap and "件数" not in cats and not reversed_dir:
            reasons_t.append(("件数", "Wilson の幅が重なるだけで、差の向きは言えない")); cats.add("件数")
    if base is None: cls = "不明"; cls_why = "比べる plain の run が無い (baseline_run)"
    elif up: cls = "効いた"; cls_why = cmp_txt
    elif "方法" in cats: cls = "方法"; cls_why = "方法の疑いが残る。「理論が悪い」と記録しない (判定保留)"
    elif "床" in cats: cls = "床"; cls_why = "床・天井で差が出る余地が無い"
    elif "件数" in cats: cls = "件数"; cls_why = "件数が足りず差を識別できない"
    elif reversed_dir and fired_ok: cls = "理論"; cls_why = "発火していて、方法の疑いが残らず、差の向きが逆"
    else: cls = "不明"; cls_why = "上のどれにも決まらない (判定保留)"
    value = {"方法": "直してから測り直す価値あり (理論の判定はまだ)", "件数": "件数を増やせば決まる: 半幅 %.0f 点以下にするには約 %d 件" % (50 * exd, __import__("math").ceil(1.96 ** 2 * 0.25 / (exd / 2) ** 2)),
             "床": "組を変える (易しい/難しい件を足す) と測り直す価値あり", "理論": "測り直す価値は低い (その仕組みの案は下げてよい)",
             "不明": "宣言 (mechanism、deviations など) を足して再判定", "効いた": "test で確かめる (dev で見ただけなら差とは言わない)"}[cls]
    reasons = ["[%s] %s" % (c, x) for c, x in reasons_t]
    doubt = cls in ("方法", "件数", "床", "不明")
    return {"classification": cls, "method_doubt": "あり" if doubt else "なし", "reasons": reasons, "basis": "; ".join(ok) or "-",
            "verdict": "%s: %s。%s" % (cls, cls_why, cmp_txt), "remeasure": value,
            "strong": len(strong), "weak": len(weak)}


def main():
    a = sys.argv[1:]
    if not a: sys.exit(__doc__)
    base = a[a.index("--base") + 1] if "--base" in a else None
    r = diagnose(a[0], base)
    print("(a) 分類: %s" % r["classification"])
    print("(b) 根拠: " + (" / ".join(r["reasons"]) or "疑いなし") + " | 確認できた: " + r["basis"] + " | " + r["verdict"])
    print("(c) 測り直す価値: " + r["remeasure"])


if __name__ == "__main__":
    main()
