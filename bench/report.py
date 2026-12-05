"""bench/results/summary.jsonl から docs/benchmarks.md (比較表) を作り直す。

決まり (spec スレッドと揃えた):
  - 比べるのは同じ回 (同じモデル・同じ量子化・同じ機械) の plain との差だけ。
  - 差がどの層のものかを「層」の列に書く。
  - 公開値は横に置くが、モデルが違う値とは直接比べない。
"""
import collections, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tasks import wilson
import tasks as _tasks
LEAK = _tasks.BFCL.leak()
HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "..", "docs", "benchmarks.md")

# 後で分かった不具合のある回 (消さずに印を付ける)
KNOWN = {r: "道具の定義の変換に不具合があり (引数の名前が type のとき)、5 問 (simple_317、multiple_77/102/115/175) が全試作で落ちていた。差の比較は全試作に同じだけ効くが、正解率は低めに出ている"
         for r in ['20261130-193436', '20261130-195057', '20261130-195318', '20261130-195411', '20261130-195430', '20261130-195846', '20261130-200311', '20261130-200654', '20261130-201209']}

SPEC_ROW = {"bfcl": "a, b", "longqa": "c", "gen": "f", "appworld": "d, b"}  # docs/SPEC.md 0.2 の表の行


def breakdown(vr):
    """時間の内訳 (読む / 書く / 道具) の割合。spec スレッドとの取り決めで、どの種目にも必ず載せる。"""
    p, g, t = (sum((r.get(k) or 0) * r["n"] for r in vr) for k in ("prompt_ms", "gen_ms", "tool_ms"))
    tot = p + g + t
    return "" if not tot else "%.0f / %.0f / %.0f" % (100 * p / tot, 100 * g / tot, 100 * t / tot)


NAMES = {"bfcl": "BFCL v3 非 live (道具呼び出しの正しさ、AST 判定)", "longqa": "LongBench 複数文書 QA (F1)",
         "gen": "生成の一致と速さ (貪欲 128 トークン)", "appworld": "AppWorld (用事が終わる割合)"}


def load():
    p = os.path.join(HERE, "results", "summary.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def anatomy():
    p = os.path.join(HERE, "results", "anatomy.jsonl")
    return [json.loads(l) for l in open(p)] if os.path.exists(p) else []


def arch(model):
    """P16: どの作りのモデルで測ったか。0.6B の値を 4B や 27B に当てはめないため、どの表にも書く。"""
    m = model.lower()
    if "a3b" in m or "olmoe" in m or "moe" in m or "mixtral" in m:
        return "MoE"
    if "qwen3.5" in m or "qwen3.6" in m or "next" in m or "jamba" in m or "granite-4" in m:
        return "混成 (普通の注意と線形の注意)"
    return "普通の注意 (dense)"


def per_q(rid, variant):
    """回の 1 問ごとの記録 {id: row}。"""
    import glob
    out = {}
    for fp in glob.glob(os.path.join(HERE, "results", "runs", rid, "%s-*.jsonl" % variant)):
        if fp.endswith(".aw.jsonl"):
            continue
        for l in open(fp):
            try:
                r = json.loads(l)
            except ValueError:
                continue
            out[r["id"]] = r
    return out


def in_budget(rid, variant, subs):
    """P8: plain がその問題にかけた時間を予算にして、その中で正解した問題の数 (問題ごとに比べる)。"""
    base, mine = per_q(rid, "plain"), per_q(rid, variant)
    n = c = 0
    for qid, b in base.items():
        m = mine.get(qid)
        if m is None or not isinstance(b.get("ms"), (int, float)):
            continue
        n += 1
        c += bool(m.get("ok")) and (m.get("ms") or 1e18) <= b["ms"]
    return c, n


def wavg(rows, k):
    xs = [(r[k], r["n"]) for r in rows if isinstance(r.get(k), (int, float))]
    return sum(a * n for a, n in xs) / sum(n for _, n in xs) if xs else None


def f(x, d=0):
    return "" if x is None else ("%.*f" % (d, x))


def ratio(base, x):
    return "" if not base or not x else "%.2f×" % (base / x)


def main():
    rows = load()
    runs = collections.OrderedDict()
    for r in rows:
        runs.setdefault((r["run_id"], r["bench"]), []).append(r)
    md = ["# 共通ベンチマークの比較表", "",
          "全試作を同じ公開ベンチマーク・同じモデル・同じ採点で測った結果です。`bench/report.py` が `bench/results/summary.jsonl` から作ります (手で直さない)。",
          "", "読み方:", "",
          "- 比べるのは、同じ回の **plain** (同じモデルを今のエージェントと同じく OpenAI 互換 API + JSON の tool_calls で使う) との差だけです。",
          "- 正しさの差は「ポイント」(正解率の差)、速さは plain を 1 としたときの倍率 (大きいほど速い / 少ない) です。",
          "- 「層」は、その試作が変えたのが OS・言語・ランタイムのどこかです。モデルの重みはどれも同じです。",
          "- 公開値はモデルが違うので、表の下に参考として置くだけにします。",
          "- 結論に使うのは評価用 (test) の回だけです。試作の形式や文法を直すときは調整用 (dev) の問題だけを見ます。直すときに中身を見てしまった test の問題は `bench/seen.txt` に書いて集計から外します。",
          "- 正解率には 95% の幅 (Wilson) を付けます。幅が重なる差は「差がある」とは言いません。",
          "- 予想と違う結果、悪い結果も消さずに残します。",
          "- BFCL は分類をまたいで同じ質問が入っており、dev と test に同じ文の問題が 36 組ありました (implementer 4 が見つけた)。2026-11-30 21 時 (UTC) 以降の回はこれを両側から外しています。それより前の回は「重なりを除いた正解」の列で、外した場合の値を 1 問ごとの記録から出しています。", ""]
    by_bench = collections.OrderedDict()
    for (rid, b), rs in runs.items():
        by_bench.setdefault(b, []).append((rid, rs))
    for b, lst in by_bench.items():
        md += ["## " + NAMES.get(b, b), "", "SPEC 0.2 の表の行: **%s**。時間の内訳は「読む / 書く / 道具」の %%。" % SPEC_ROW.get(b, "?"), ""]
        for rid, rs in reversed(lst):
            m = rs[0]
            sp = {"test": "評価用 (test)", "dev": "調整用 (dev、表の結論には使わない)", "all": "dev と test の混在"}.get(m.get("split"), "分ける前 (混在)")
            md += ["### %s — %s (%s)、%s、%s%s" % (rid, m["model"], arch(m["model"]), m["machine"], sp, ("、" + m["note"]) if m.get("note") else ""), ""]
            if rid in KNOWN:
                md += ["> 注意: " + KNOWN[rid], ""]
            if rid < "20261201-0400" and len(set(r["variant"] for r in rs)) > 1:
                md += ["> 注意: この回は腕を替えても同じ台のままでした。前の腕と依頼文が同じ腕（mcp、mcp_search、lookup、plain_ngram など）は、読み込みがエンジンの記録から返り、読む時間が短く出ています（mcp で 558ms が 41ms）。正しさには影響しません。時間の比べは、2026-12-01 04:00Z 以降の回（腕ごとに台を立て直す）で見てください", ""]
            mx = max((r.get("max_ctx_tok") or 0) for r in rs)
            md += ["文脈の幅 %s トークン、1 件で使った最大 %s トークン (P17)。" % (m.get("ctx", "?"), mx or "?"), ""]
            if m.get("engine_ver"):
                md += ["エンジン: %s %s、引数 `%s %s`、%s、モデル %s バイト (先頭のハッシュ %s)、テンプレートのハッシュ %s" % (
                    m.get("engine"), m.get("engine_ver"), m.get("engine_args", ""), m.get("engine_env_args", ""), m.get("sampling"),
                    m.get("model_bytes"), m.get("model_sha_head64m"), m.get("chat_template_sha", "?")), ""]
            var = collections.OrderedDict()
            for r in rs:
                var.setdefault(r["variant"], []).append(r)
            base = var.get("plain")
            if not base:
                md += ["(plain がないので比べられない)", ""]
                continue
            subs = [r["subset"] for r in base]
            if b == "longqa":
                md += ["| 試作 | 層 | F1 | 差 | 最初のトークンまで ms | 速さ | 作り置き ms | 読んだトークン | 内訳 % |", "|---|---|---|---|---|---|---|---|---|"]
            elif b == "gen":
                md += ["| 試作 | 層 | plain と同じ出力 | tok/s | 速さ | 内訳 % |", "|---|---|---|---|---|---|"]
            else:
                md += ["| 試作 | 段 | 層 | 正解 | 正解率 (95% の幅) | 差 (ポイント) | 往復 | 読んだトークン | 書いたトークン | 書く量 | 読む ms | 書く ms | 道具 ms | 合計 ms/問 (中央値) | 速さ | 内訳 % | 前向き計算 | plain の時間内で正解 | 重なりを除いた正解 |" + (" 申告したが違った |" if b == "appworld" else ""),
                       "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|" + ("---|" if b == "appworld" else "")]
            for v, vr in var.items():
                vr = [r for r in vr if r["subset"] in subs]
                bv = [r for r in base if r["subset"] in {x["subset"] for x in vr}]  # 同じ分類どうしだけで比べる
                bacc = wavg(bv, "acc")
                n, c = sum(r["n"] for r in vr), sum(r["correct"] for r in vr)
                acc = wavg(vr, "acc")
                if b == "longqa":
                    bf, vf = wavg(bv, "f1"), wavg(vr, "f1")
                    md.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (v, vr[0].get("layer", ""), f(vf, 1), "" if v == "plain" else "%+.1f" % (vf - bf),
                              f(wavg(vr, "ttft_ms")), ratio(wavg(bv, "ttft_ms"), wavg(vr, "ttft_ms")), f(wavg(vr, "prep_ms")), f(wavg(vr, "prompt_tok")), breakdown(vr)))
                elif b == "gen":
                    md.append("| %s | %s | %d/%d | %s | %s | %s |" % (v, vr[0].get("layer", ""), c, n, f(wavg(vr, "tok_s"), 1),
                              ratio(wavg(vr, "tok_s"), wavg(bv, "tok_s")), breakdown(vr)))
                else:
                    lo, hi = wilson(c, n)
                    ic, inn = in_budget(rid, v, [r["subset"] for r in vr])
                    extra = (" %d/%d |" % (sum(r.get("false_done", 0) for r in vr), sum(r.get("claimed", 0) for r in vr))) if b == "appworld" else ""
                    rows_q = [r for r in per_q(rid, v).values() if r["id"] not in LEAK]
                    nl = "%d/%d (%.1f%%)" % (sum(bool(r["ok"]) for r in rows_q), len(rows_q), 100 * sum(bool(r["ok"]) for r in rows_q) / max(1, len(rows_q))) if b == "bfcl" and rows_q else ""
                    md.append(("| %s | %s | %s | %d/%d | %.1f%% (%.0f〜%.0f) | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |" % (
                        v, vr[0].get("stage", ""), vr[0].get("layer", ""), c, n, 100 * acc, 100 * lo, 100 * hi, "" if v == "plain" else "%+.1f" % (100 * (acc - bacc)),
                        f(wavg(vr, "turns"), 1), f(wavg(vr, "prompt_tok")), f(wavg(vr, "gen_tok"), 1), ratio(wavg(bv, "gen_tok"), wavg(vr, "gen_tok")),
                        f(wavg(vr, "prompt_ms")), f(wavg(vr, "gen_ms")), f(wavg(vr, "tool_ms")), "%s (%s)" % (f(wavg(vr, "ms")), f(wavg(vr, "ms_median"))), ratio(wavg(bv, "ms"), wavg(vr, "ms")), breakdown(vr), f(wavg(vr, "fwd"), 1),
                        "%d/%d" % (ic, inn) if inn else "", nl)) + extra)
            if b == "appworld":
                md += ["", "続けて渡したとき (SPEC 14 章): " + "; ".join("**%s** 人の合図なしで終えた %s 件、束の時間 %s 秒、何も動いていない時間 %s%%" % (
                    v, sum(r.get("done_without_human", 0) for r in vr), vr[0].get("queue_wall_s"), vr[0].get("idle_pct")) for v, vr in var.items())]
            pk = [(v, vr) for v, vr in var.items() if vr[0].get("k")]
            if pk:
                md += ["", "何回解いても通る割合 (k=%d、温度 %s、種 0〜k−1):" % (pk[0][1][0]["k"], m.get("temperature")), "",
                       "| 試作 | pass^k (k 回とも正解) | pass@k (1 回でも正解) |", "|---|---|---|"]
                for v, vr in pk:
                    nq = sum(r["n_q"] for r in vr)
                    pa, py = sum(r["pass_all"] for r in vr), sum(r["pass_any"] for r in vr)
                    lo, hi = wilson(pa, nq)
                    md.append("| %s | %d/%d (%.0f%%、幅 %.0f〜%.0f) | %d/%d |" % (v, pa, nq, 100 * pa / nq, 100 * lo, 100 * hi, py, nq))
            if b == "bfcl" and len(subs) > 1:
                md += ["", "分類ごとの正解 (plain → 各試作):", "", "| 分類 | " + " | ".join(var) + " |", "|---|" + "---|" * len(var)]
                for s in subs:
                    cells = []
                    for v, vr in var.items():
                        x = next((r for r in vr if r["subset"] == s), None)
                        cells.append("%d/%d" % (x["correct"], x["n"]) if x else "")
                    md.append("| %s | %s |" % (s, " | ".join(cells)))
            an = [x for x in anatomy() if x["run_id"] == rid]
            if an:
                x = an[-1]
                w = sum(x[k] for k in x if k.startswith("w_")) or 1
                rd = sum(x[k] for k in x if k.startswith("r_")) or 1
                md += ["", "plain が書いたトークンの中身 (`bench/anatomy.py`、部分ごとに数えた近似): 決まった文字 %.0f%%、文脈から写せる値 %.0f%%、選択と生成 %.0f%%、呼び出しの外の説明 %.0f%%。読んだトークン: 変わらない文 %.0f%%、道具の説明 %.0f%%、依頼文 %.0f%%。" % (
                    tuple(100 * x[k] / w for k in ("w_fixed", "w_copy", "w_choice", "w_prose")) + tuple(100 * x[k] / rd for k in ("r_fixed", "r_tools", "r_question")))]
            md += ["", "試作の中身: " + "; ".join("**%s** %s" % (v, vr[0].get("about", "")) for v, vr in var.items()), ""]
    # P15: 台を立て直した回どうしで、同じ腕・同じモデル・同じ機械の出力が一致した割合
    md += ["## 腕の中のばらつき (P15)", "",
           "同じ腕を、モデルの台 (llama-server) を立て直した別の回で解いた問題どうしを比べ、呼び出し (BFCL) が完全に一致した割合です。分かれた分だけ、表の差は 95% の幅より不確かになります。", "",
           "| 種目 | モデル | 機械 | 腕 | 比べた問題 | 一致 | 正誤が分かれた |", "|---|---|---|---|---|---|---|"]
    import glob as _g
    groups = collections.defaultdict(list)
    for (rid, b), rs in runs.items():
        if b != "bfcl":
            continue
        for v in {r["variant"] for r in rs}:
            groups[(b, rs[0]["model"], rs[0]["machine"], v, rs[0].get("git", ""))].append(rid)  # 同じ版のコードどうしだけ比べる
    for (b, model, mach, v, _git), rids in sorted(groups.items()):
        if len(rids) < 2:
            continue
        recs = [per_q(r, v) for r in rids if r not in KNOWN]
        recs = [x for x in recs if x]
        if len(recs) < 2:
            continue
        n = same = flip = 0
        for i in range(len(recs)):
            for j in range(i + 1, len(recs)):
                for qid in set(recs[i]) & set(recs[j]):
                    a, c = recs[i][qid], recs[j][qid]
                    n += 1
                    same += json.dumps(a.get("calls"), sort_keys=True) == json.dumps(c.get("calls"), sort_keys=True)
                    flip += bool(a.get("ok")) != bool(c.get("ok"))
        if n:
            md.append("| %s | %s | %s | %s | %d | %.1f%% | %d |" % (b, model, mach, v, n, 100 * same / n, flip))
    md.append("")
    pub = os.path.join(HERE, "public.md")
    if os.path.exists(pub):
        md += [open(pub).read()]
    open(OUT, "w").write("\n".join(md) + "\n")
    print("wrote", os.path.relpath(OUT))


if __name__ == "__main__":
    main()
