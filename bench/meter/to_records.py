"""meter の記録 (bench/results/meter/*.jsonl) を、records.csv / 計測の記録.xlsx の行にする。build_records.py が呼ぶ。"""
import collections, glob, json, os

from .stats import wilson  # noqa: F401  (build_records と同じ式)

NEW_COLS = ["往復数(合計)", "巻き戻し(合計)", "文脈の最大(トークン)", "費用($)", "費用の種類", "エンジン・設定", "方法の疑い", "判定"]


def engine_str(e):
    keys = ["version", "build", "chat_template_sha", "tool_format", "parallel_tool_calls", "ctx", "threads", "cache_ram", "quant", "extra_args"]
    return "; ".join("%s=%s" % (k, e[k]) for k in keys if e.get(k) not in (None, "")) + "; " + "; ".join(
        "%s=%s" % (k, v) for k, v in e.items() if k not in keys and v not in (None, ""))


def meter_rows(res_dir):
    from .diagnose import diagnose
    out = []
    for f in sorted(glob.glob(os.path.join(res_dir, "meter", "*.jsonl"))):
        with open(f) as fh:
            ev = [json.loads(l) for l in fh if l.strip()]
        heads = [e for e in ev if e["type"] == "run"]
        if not heads: continue
        h = heads[0]
        tasks = [e for e in ev if e["type"] == "task"]
        off = h.get("official") or {}
        offtxt = ""
        if off.get("score") is not None:
            offtxt = "%s%% (%s)" % (off["score"], off.get("source", "")) + (" 条件: " + off["conditions"] if off.get("conditions") else "")
        base = {"ベンチ": h["bench"], "分割": h.get("split", ""), "モデル": h["model"], "腕": h["arm"], "担当": h.get("owner", ""),
                "コード版": h.get("commit", ""), "公式値(参考)": offtxt, "出どころ": os.path.relpath(f, os.path.dirname(os.path.dirname(res_dir))),
                "run": h["run"], "日付(UTC)": h["at"][:16].replace("T", " "), "エンジン・設定": engine_str(h.get("engine", {})),
                "費用の種類": "実費" if h["price"] != "local" else "ローカル(費用0)"}
        notes = [h.get("note", "")]
        if h.get("commit_dirty"): notes.append("未コミットの変更あり")
        if h.get("main_behind") not in ("0", "?", None): notes.append("main より %s 古い" % h["main_behind"])
        if h.get("precheck"): notes.append("前検査 " + h["precheck"])
        from . import config as K
        cok, creason = K.status(h)
        if cok is False:  # 別設定・設定の不一致は無効 (消さずに残す)
            for t in tasks:
                if t["valid"]: t["valid"] = False; t["invalid_reason"] = (t["invalid_reason"] + "; " if t["invalid_reason"] else "") + creason
        if h.get("config_hash"): notes.append("設定 %s@%s" % (h["config_hash"], h.get("config_main_commit", "")))
        by = collections.OrderedDict()
        for t in tasks:  # 同じ件は最後の記録を採る (回し直しの二重計上を防ぐ)
            by[t["task"]] = t
        for valid in (True, False):
            ts = [t for t in by.values() if bool(t["valid"]) == valid]
            if not ts: continue
            scorer = ",".join(sorted({t["scorer"] for t in ts}))
            d = dict(base)
            d.update({"通過": sum(1 for t in ts if t["passed"]), "件数": len(ts), "有効": "有効" if valid else "無効",
                      "無効の理由": "" if valid else "; ".join(sorted({t["invalid_reason"] for t in ts if t["invalid_reason"]})),
                      "往復数(合計)": sum(t["turns"] for t in ts), "巻き戻し(合計)": sum(t["rewinds"] for t in ts),
                      "文脈の最大(トークン)": max(t["ctx_max"] for t in ts), "費用($)": round(sum(t["usd"] for t in ts), 4),
                      "備考": "; ".join(x for x in notes + ["採点: " + scorer, "ids: " + ",".join(sorted(t["task"] for t in ts))[:200]] if x)})
            if valid:
                dg = diagnose(f, os.path.join(res_dir, "meter", h["baseline_run"] + ".jsonl") if h.get("baseline_run") else None)
                d["方法の疑い"] = dg["method_doubt"] + (": " + " / ".join(dg["reasons"]) if dg["reasons"] else "(根拠: " + dg["basis"] + ")")
                d["判定"] = dg["verdict"] + " 【測り直す価値】" + dg["remeasure"]
            out.append(d)
    return out


def legacy_stats(xs, price_name="sonnet-4.5"):
    """今の runner の記録 (mcpmark の per_turn つき) の往復数・文脈の最大・見積もり費用。per_turn が無ければ {}。"""
    from . import cost as C
    xs = [x for x in xs if x.get("per_turn")]
    if not xs: return {}
    usd = sum(C.task_usd(C.split_cache([(a, b) for a, b, *_ in x["per_turn"]]), C.PRICES[price_name]) for x in xs)
    return {"往復数(合計)": sum(len(x["per_turn"]) for x in xs), "文脈の最大(トークン)": max(a for x in xs for a, *_ in x["per_turn"]),
            "費用($)": round(usd, 4), "費用の種類": "見積(%s 単価・キャッシュ込み。ローカルの往復数のまま)" % price_name}
