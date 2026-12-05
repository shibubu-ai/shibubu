#!/usr/bin/env python3
"""計測の記録 (1 行 = 1 計測) を全部集めて records.csv と 計測の記録.xlsx を作る。

自動で読むもの: bench/results/summary.jsonl, /mnt/project-files/agentos/results/arms.csv (または
bench/results/aw-*/ の csv)、bench/results/aw-test-normal/*.csv, bench/results/bfcl4*/**/score,
bench/results/mcpmark/*.jsonl。
手で足すもの: bench/records/manual.csv (自動で拾えない計測、無効の回、公式値つきの行)。
無効の札: bench/records/overrides.csv (run 名で当てる)。
使い方は bench/records/README.md。
"""
import csv, json, glob, os, re, subprocess, math, sys, collections, datetime

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))
from bench.meter.stats import wilson  # noqa: E402  (計測器と同じ式)
from bench.meter.to_records import NEW_COLS, meter_rows, legacy_stats  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RES = os.path.join(REPO, "bench", "results")
HERE = os.path.dirname(os.path.abspath(__file__))
ARMS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "arms.csv")  # 共有置き場にも同じ物がある (/mnt/project-files/agentos/results/arms.csv)
COLS = ["日付(UTC)", "ベンチ", "件の組", "分割", "モデル", "腕", "通過", "件数", "率(%)", "Wilson下", "Wilson上",
        "値の種類", "コード版", "担当", "有効", "無効の理由", "公式値(参考)", "出どころ", "run", "記録のコミット", "備考"] + NEW_COLS

_gc = {}
def gitinfo(path):
    """その記録を最初に入れたコミットの (日付, 短いハッシュ)"""
    rel = os.path.relpath(path, REPO)
    if rel in _gc: return _gc[rel]
    try:
        o = subprocess.run(["git", "-C", REPO, "log", "--diff-filter=A", "--format=%cI %h", "--", rel],
                           capture_output=True, text=True).stdout.strip().splitlines()
        v = o[-1].split() if o else ["", ""]
    except Exception:
        v = ["", ""]
    _gc[rel] = (v[0][:16].replace("T", " "), v[1] if len(v) > 1 else "")
    return _gc[rel]

def row(**k):
    r = {c: "" for c in COLS}
    r.update(k)
    if r["有効"] == "": r["有効"] = "有効"
    n, p = r["件数"], r["通過"]
    if r["率(%)"] == "" and n not in ("", 0) and p != "":
        r["率(%)"] = round(100*p/n, 1)
    if r["Wilson下"] == "" and n not in ("", 0) and p != "" and r["値の種類"] in ("通過率", ""):
        r["Wilson下"], r["Wilson上"] = wilson(p, n)
        if r["値の種類"] == "": r["値の種類"] = "通過率"
    return r

rows = []

# ---- 1. summary.jsonl (BFCL v3 非 live、longqa、初期の appworld) ----
sp = os.path.join(RES, "summary.jsonl")
gd, gh = gitinfo(sp)
for l in open(sp):
    if not l.strip(): continue
    r = json.loads(l)
    rid = r.get("run_id", "")
    d = ""
    m = re.match(r"(\d{4})(\d\d)(\d\d)-(\d\d)(\d\d)", rid)
    if m: d = "%s-%s-%s %s:%s" % m.groups()
    bench = {"bfcl": "BFCL v3 非 live (自前の判定)", "longqa": "LongBench 複数文書 QA", "appworld": "AppWorld"}.get(r["bench"], r["bench"])
    note = "; ".join(x for x in [r.get("note", ""), "layer=" + str(r.get("layer", "")), r.get("about", "")] if x and x != "layer=")
    if r["bench"] == "longqa":
        out = row(**{"日付(UTC)": d, "ベンチ": bench, "件の組": r.get("subset") or "", "分割": r.get("split", ""),
                     "モデル": r["model"], "腕": r.get("variant", ""), "件数": r.get("n", ""), "率(%)": round(100*r.get("f1", 0), 1) if r.get("f1") is not None else "",
                     "値の種類": "F1", "コード版": r.get("git", ""), "担当": "", "出どころ": "bench/results/summary.jsonl",
                     "run": rid, "記録のコミット": gh, "備考": note})
    else:
        c = r.get("correct", r.get("tgc"))
        out = row(**{"日付(UTC)": d, "ベンチ": bench, "件の組": r.get("subset") or "", "分割": r.get("split", ""),
                     "モデル": r["model"], "腕": r.get("variant", ""), "通過": c if c is not None else "", "件数": r.get("n", ""),
                     "コード版": r.get("git", ""), "担当": "", "出どころ": "bench/results/summary.jsonl",
                     "run": rid, "記録のコミット": gh, "備考": note})
    rows.append(out)

# ---- 2. arms.csv (AppWorld と MCPMark の 1 件ごとの台帳。run×腕ごとに集計) ----
def load_arms():
    if os.path.exists(ARMS):
        return list(csv.DictReader(open(ARMS)))
    out = []
    for f in glob.glob(os.path.join(RES, "**", "arms", "*.csv"), recursive=True):
        out += list(csv.DictReader(open(f)))
    return out
g = collections.OrderedDict()
for r in load_arms():
    key = (r["owner"], r["run"], r["split"], r["model"], r["arm"])
    g.setdefault(key, []).append(r)
for (owner, run, split, model, arm), rs in g.items():
    n = len(rs); k = sum(int(float(x["finished"] or 0)) for x in rs)
    t = min(x["added_at"] for x in rs).replace("T", " ").replace("Z", "")
    commit = next((x.get("commit") for x in rs if x.get("commit")), "")
    if owner == "runner64":
        bench = "MCPMark (Filesystem)"; unit = "tune 5 件(易しい組)"
    elif owner == "approach" and arm == "oracle":
        bench = "AppWorld (上限の分析、モデルなし)"; unit = "mixed"
    else:
        bench = "AppWorld"; unit = ""
    rr = row(**{"日付(UTC)": t, "ベンチ": bench, "件の組": unit, "分割": split, "モデル": model, "腕": arm, "通過": k, "件数": n,
                "コード版": commit, "担当": owner, "出どころ": "results/arms.csv",
                "run": run, "備考": "通過 = 採点の全テスト通過 (finished)。ids: " + ",".join(sorted(x["task_id"] for x in rs))[:200]})
    rows.append(rr)

# ---- 3. test_normal (aw-test-normal/*.csv、1 件ごと) ----
for f in sorted(glob.glob(os.path.join(RES, "aw-test-normal", "*.csv"))):
    gd, gh = gitinfo(f)
    rs = list(csv.DictReader(open(f)))
    by = collections.OrderedDict()
    for r in rs:
        r["arm"] = r.get("arm") or r.get("variant"); r["passed_all"] = r.get("passed_all") or r.get("passed") or "0"
        r.setdefault("note", "counted")
        by.setdefault(r["arm"], []).append(r)
    runner = os.path.basename(f)[:-4]
    for arm, xs in by.items():
        counted = [x for x in xs if x.get("note", "counted") in ("counted", "extra")]
        inval = [x for x in xs if x.get("note", "counted") not in ("counted", "extra")]
        if counted:
            rows.append(row(**{"日付(UTC)": gd, "ベンチ": "AppWorld", "件の組": "test_normal 余り別", "分割": "test",
                               "モデル": "Qwen3.5-4B-Q4_K_M", "腕": arm, "通過": sum(int(x["passed_all"] or 0) for x in counted), "件数": len(counted),
                               "担当": runner, "出どころ": "bench/results/aw-test-normal/" + os.path.basename(f), "run": runner,
                               "記録のコミット": gh, "備考": "ids: " + ",".join(x["id"] for x in counted) + ("  (note=extra の件は参考で本数に入れるかは spec 2 の決め)" if any(x.get("note") == "extra" for x in counted) else "")}))
        if inval:
            rows.append(row(**{"日付(UTC)": gd, "ベンチ": "AppWorld", "件の組": "test_normal 余り別", "分割": "test",
                               "モデル": "Qwen3.5-4B-Q4_K_M", "腕": arm, "通過": sum(int(x["passed_all"] or 0) for x in inval), "件数": len(inval),
                               "有効": "無効", "無効の理由": "記録の note=invalid (2 時間の上限など)",
                               "担当": runner, "出どころ": "bench/results/aw-test-normal/" + os.path.basename(f), "run": runner,
                               "記録のコミット": gh, "備考": "ids: " + ",".join(x["id"] for x in inval)}))

# ---- 4. BFCL-V4 公式の bfcl generate/evaluate (枚ごと) ----
assign = {}
ap = os.path.join(REPO, "bench", "bfcl4_assign.md")
if os.path.exists(ap):
    for l in open(ap):
        m = re.match(r"\|\s*([SL]\d+)\s*\|\s*(\d+)\s*\|\s*(\w+)\s*\|\s*(\w+)\s*\|\s*(\d+)\s*\|", l)
        if m: assign[m.group(1)] = ("runner " + m.group(2), m.group(3))
LLAMA_OFFICIAL = {"parallel_multiple": 79.0, "parallel": 88.5}
for d in sorted(glob.glob(os.path.join(RES, "bfcl4", "*")) + glob.glob(os.path.join(RES, "bfcl4_llama32", "*"))):
    if not os.path.isdir(d): continue
    tag = os.path.basename(d)
    llama = "bfcl4_llama32" in d
    sc = glob.glob(os.path.join(d, "score", "**", "BFCL_v4_*_score.json"), recursive=True)
    if not sc: continue
    gd, gh = gitinfo(d if os.path.isdir(d) else d)
    gd2, gh2 = gitinfo(sc[0])
    rd = os.path.join(d, "README.md")
    txt = open(rd).read() if os.path.exists(rd) else ""
    arm = ""
    mm = re.search(r"\b(guided_seam2_late|guided_seam2|guided_seam|plain|copy_seam2)\b", txt)
    if llama: arm = tag
    elif re.match(r"[SL]\d+", tag) and re.sub(r"[a-z_]+$", "", tag) in assign: arm = assign[re.sub(r"[a-z_]+$", "", tag)][1]
    elif mm: arm = mm.group(1)
    else: arm = "(枚 %s の README か assign 表を参照)" % tag
    if tag.endswith("late") and "late" not in arm and not llama: arm += "(late)"
    model = "Llama-3.2-3B-Instruct-Q4_K_M" if llama else "Qwen3.5-4B-Q4_K_M"
    # 有効なスコアだけ (MiniCPM の枠に入っている score は公式の表の枠名で、モデルの名前ではない)
    for s in sorted(sc):
        j = json.loads(open(s).readline())
        cat = re.sub(r"BFCL_v4_|_score\.json", "", os.path.basename(s))
        k, n = j.get("correct_count"), j.get("total_count")
        if n is None: continue
        off = ""
        if llama and cat in LLAMA_OFFICIAL and tag.startswith("official"):
            off = "%.1f%% (BFCL 公式の表、Llama-3.2-3B-Instruct FC、公式の書式)" % LLAMA_OFFICIAL[cat]
        note = "公式 bfcl generate/evaluate (bfcl-eval 2026.3.23)、llama.cpp 808d1fe、-t 4。"
        if llama and tag.startswith("plain"): note += "tools 直渡し (書式が公式と違う版。parallel 系の 0% は書式の不具合と確定)。"
        if llama and tag.startswith("official"): note += "公式の LlamaHandler の書式 (/v1/completions)。"
        rows.append(row(**{"日付(UTC)": gd2, "ベンチ": "BFCL-V4 公式の手順", "件の組": cat, "分割": "(公式データ)", "モデル": model, "腕": arm,
                           "通過": k, "件数": n, "担当": assign.get(re.sub(r"[a-z_]+$", "", tag), ("", ""))[0] if not llama else "runner 69",
                           "公式値(参考)": off, "出どころ": os.path.relpath(s, REPO), "run": tag, "記録のコミット": gh2, "備考": note}))

# ---- 5. MCPMark の下見・Postgres dev (1 件ごとの jsonl を run×腕に集計) ----
for f in sorted(glob.glob(os.path.join(RES, "mcpmark", "*.jsonl"))):
    gd, gh = gitinfo(f)
    by = collections.OrderedDict()
    for l in open(f):
        if not l.strip(): continue
        r = json.loads(l)
        by.setdefault((r.get("note", ""), r.get("arm", ""), r.get("server", "filesystem")), []).append(r)
    for (note, arm, server), xs in by.items():
        t = min(x.get("at", "") for x in xs)[:16].replace("T", " ")
        rows.append(row(**{"日付(UTC)": t or gd, "ベンチ": "MCPMark (%s)" % server, "件の組": "下見/dev", "分割": "dev" if "dev" in note else "",
                           "モデル": xs[0].get("model", ""), "腕": arm, "通過": sum(1 for x in xs if x.get("ok")), "件数": len(xs),
                           "担当": "implementer 4 / runner 2", "出どころ": "bench/results/mcpmark/" + os.path.basename(f),
                           "run": note, "記録のコミット": gh,
                           "公式値(参考)": "Sonnet 4.5 32.1% / gpt-5.2 57.5% (MCPMark 順位表、127 課題、別モデル。並べるのは参考のみ)",
                           "備考": "課題: " + ",".join(x.get("task", "") for x in xs), **legacy_stats(xs)}))

# ---- 5b. 計測器 (bench/meter) の記録: 往復ごとの文脈・費用・巻き戻し・エンジン設定つき ----
for d in meter_rows(RES):
    rows.append(row(**d))

# ---- 6. 手で足す行と無効の札 ----
mp = os.path.join(HERE, "manual.csv")
if os.path.exists(mp):
    for r in csv.DictReader(open(mp)):
        d = {c: r.get(c, "") for c in COLS}
        for c in ("通過", "件数"):
            if d[c] != "": d[c] = int(d[c])
        for c in ("率(%)", "Wilson下", "Wilson上"):
            if d[c] != "": d[c] = float(d[c])
        rows.append(row(**d))
rr_all = {}
op = os.path.join(HERE, "overrides.csv")
if os.path.exists(op):
    for r in csv.DictReader(open(op)):
        rr_all[r["run"]] = r
for r in rows:
    o = rr_all.get(r["run"])
    if o and r["有効"] == "有効" and (not o.get("arm") or o["arm"] == r["腕"]):
        r["有効"] = o["有効"]; r["無効の理由"] = o["理由"]

rows.sort(key=lambda r: (r["日付(UTC)"] or "9999", r["ベンチ"], r["run"], r["腕"], r["件の組"]))
# 重複の検査 (arms.csv と summary.jsonl の AppWorld が同じ回を指すことがある。消さずに印を付ける)
for r in rows:
    r["_k"] = (r["ベンチ"], r["run"], r["腕"], r["件の組"], r["モデル"])
cnt = collections.Counter(r["_k"] for r in rows)
for r in rows:
    if cnt[r["_k"]] > 1 and r["出どころ"] != "bench/results/summary.jsonl":
        r["備考"] = (r["備考"] + " [同じ鍵の行が複数]").strip()
    del r["_k"]

with open(os.path.join(HERE, "records.csv"), "w", newline="") as f:
    w = csv.DictWriter(f, COLS); w.writeheader(); w.writerows(rows)
print("rows", len(rows))

# ---- xlsx ----
try:
    import openpyxl
    from openpyxl.styles import Font, PatternFill, Alignment
    from openpyxl.utils import get_column_letter
except ImportError:
    print("openpyxl が無いので xlsx は作らない (records.csv だけ)"); sys.exit(0)
wb = openpyxl.Workbook()
ws = wb.active; ws.title = "計測記録"
ws.append(COLS)
for c in ws[1]:
    c.font = Font(bold=True, color="FFFFFF"); c.fill = PatternFill("solid", fgColor="3B4A6B"); c.alignment = Alignment(vertical="top", wrap_text=True)
for r in rows:
    ws.append([r[c] for c in COLS])
gray = PatternFill("solid", fgColor="EEEEEE"); amber = PatternFill("solid", fgColor="FFF2CC")
for i, r in enumerate(rows, start=2):
    if r["有効"].startswith("無効"):
        for c in ws[i]: c.fill = gray; c.font = Font(color="888888", italic=True)
    elif r["有効"] != "有効":
        for c in ws[i]: c.fill = amber
widths = [17, 24, 22, 9, 28, 24, 7, 7, 8, 8, 8, 9, 10, 14, 14, 40, 34, 34, 30, 10, 60, 9, 9, 12, 9, 26, 60, 60, 34]
for i, w in enumerate(widths, start=1): ws.column_dimensions[get_column_letter(i)].width = w
ws.freeze_panes = "H2"; ws.auto_filter.ref = ws.dimensions

def sheet(name, lines):
    s = wb.create_sheet(name)
    for l in lines: s.append(list(l) if isinstance(l, (list, tuple)) else [l])
    s.column_dimensions["A"].width = 38; s.column_dimensions["B"].width = 110
    for row_ in s.iter_rows():
        for c in row_: c.alignment = Alignment(wrap_text=True, vertical="top")
    return s
sheet("列の説明", [
    ("列", "意味"),
    ("日付(UTC)", "arms.csv の追加時刻、summary.jsonl の run_id、bfcl4・aw-test-normal は記録をリポジトリに入れたコミットの時刻 (計測そのものの時刻とは数十分〜数時間ずれる)"),
    ("ベンチ / 件の組", "ベンチマーク名と、その中の組 (分類名、dev12、test_normal の余りなど)"),
    ("分割", "dev (調整用) / train / tune / test。結論に使うのは test だけ。dev で調整した腕を dev で比べても差とは言わない"),
    ("腕", "plain が基準 (同じモデルを素のまま)。pager、h23 などは murasaki 側の試作。公式の値の行は「公式の値」"),
    ("通過 / 件数 / 率", "AppWorld は採点の全テスト通過 (finished) の数。BFCL は公式の判定の正解数。LongBench は F1 (通過なし)"),
    ("Wilson下・上", "95% Wilson 区間 (%)。区間が重なる差は「差がある」と言わない"),
    ("有効", "有効 / 無効 (数えない。理由を右の列に書き、消さずに残す) / 一部無効 / 参考(数字に使わない)"),
    ("公式値(参考)", "公式の点数がある分だけ。モデル・量子化・設定が違うことが多いので差は取らず、基準の目安として並べる"),
    ("コード版", "計測に使ったコードのコミット (記録にある分だけ)"),
    ("記録のコミット", "その結果ファイルを最初にリポジトリへ入れたコミット"),
    ("往復数・巻き戻し・文脈の最大", "計測器 (bench/meter) の記録、または往復ごとの記録 (per_turn) がある行だけ。巻き戻し = 文脈の先頭を変えた往復の数 (キャッシュが当たらなくなる)"),
    ("費用($)・費用の種類", "キャッシュ当たり込み (読み出し 0.1 倍、書き込み 1.25 倍)。種類が「実費」以外は見積もり (ローカルの往復数のまま単価を掛けた値で、クラウドのモデルの値ではない)"),
    ("方法の疑い・判定", "効かなかったとき、理論が悪いのか方法が悪いのかの識別 (bench/meter/diagnose.py)。方法の疑いが 1 つでも残る間は「理論が悪い」と書かず「判定保留」"),
    ("エンジン・設定", "llama.cpp などの版、チャット書式の指紋、並列呼び出し可否、ctx、スレッド。計測器の run 行から"),
])
sheet("使い方(追記)", [
    ("手順", "内容"),
    ("0", "新しい計測は bench/meter の Meter で書く (手順は bench/meter/README.md)。有料の計測は前検査 (python3 -m bench.meter.precheck 計画.json) が先。bench/results/meter/*.jsonl は 5 以降の build が自動で拾う。"),
    ("1", "新しい計測の結果ファイルを、いつもの置き場に入れる (AppWorld は arms.csv の台帳、BFCL-V4 は bench/results/bfcl4/<枚>/、MCPMark は bench/results/mcpmark/、summary.jsonl は bench/run.py が書く)。これらは build が自動で拾う。"),
    ("2", "自動で拾えない計測 (τ² など)・無効の回・公式値の行は bench/records/manual.csv に 1 行足す (列は records.csv と同じ。通過と件数は数、率と Wilson は空でよい)。"),
    ("3", "既存の回を後から無効にするときは bench/records/overrides.csv に run 名・有効・理由・(腕) を足す。行は消さない。"),
    ("4", "python3 bench/records/build_records.py を実行 → bench/records/records.csv と 計測の記録.xlsx ができる (openpyxl が要る)。"),
    ("5", "できた xlsx を /mnt/project-files/agentos/results/計測の記録.xlsx にも写す。PR を出してマージ。"),
    ("置き場", "リポジトリ: bench/records/ (build_records.py, manual.csv, overrides.csv, records.csv, README.md)。プロジェクトの共有: /mnt/project-files/agentos/results/計測の記録.xlsx"),
    ("決まり", "悪い結果・無効の回も消さない。平均や差を書くときは同じ回の plain との比べだけ。test の結果を見て腕を直さない。"),
])
sheet("取り込めていないもの", [
    ("対象", "状況"),
    ("experiments/exp1〜exp13 の速さの計測 (計測 1〜7 ほか)", "通過率でなく時間・トークンの計測で、列が合わないため未取り込み。必要なら manual.csv に値の種類=速さで足す。"),
    ("bench/results/runs/*/ の 1 問ごとの記録", "summary.jsonl に集計済み。1 問ごとは載せていない。"),
    ("results/language/z1*.jsonl、r5/summary.jsonl、aw41/*", "別の形式。z1 の一部は arms.csv の language 行に入っている。aw41 と r5 は未取り込み。"),
    ("τ²-bench の区切り 2・3 (runner 65)", "回し直し中。結果が出たら manual.csv に足す。"),
    ("MCPMark の Sonnet 4.5 (murasaki あり 1 回)", "未着手 (費用の見積もり待ち)。"),
    ("AppWorld の summary.jsonl 行と arms.csv の重なり", "同じ回が両方に出ることがある。ベンチ・run・腕・件の組・モデルが同じ行には備考に印が付く。数えるときは出どころ = results/arms.csv を優先。"),
    ("無効の理由の網羅", "inbox-spec の報告から拾えた分だけ。見つかった無効は manual.csv か overrides.csv に足す。"),
])
out = os.path.join(HERE, "計測の記録.xlsx")
wb.save(out); print("saved", out)
