"""測量器: 帳簿（最小と実際の比）を、決まった手順で測り直す道具。方法は docs/survey.md。

モデルも AppWorld も回さない。記録（appworld_run.py の --out の行、arms/*.csv）とお手本の帳簿
（experiments/approach/results/ledger_oracle147.json）を読んで、数えるだけ。

  python bench/survey.py ledger [--runs a.jsonl[=腕] ...] [--oracle ...] [--json out.json]
      各行（往復、書く、新しく読む、読んだ合計、API 呼び出し、秒、終わる、確かめの通過）の
      最小・実際・比を、比の取り方 3 つ（合計の比、用事ごとの比の中央値、幾何平均）と 95% の幅で出す。
      「終わった」は採点を通った数だけ。走り切った数は別の列にして、終わったには混ぜない。
  python bench/survey.py audit [--runs ...] [--arms 'dir/*.csv']
      腕の取り違え・記録の使い回し・採点と走り切りの混同・同じ札で結果が違う行を探す。
  python bench/survey.py bfcl --run-dir bench/results/runs/<id> --tokenizer tok.json
      別のベンチ（BFCL）で較正: 回す前に計算できる「書く量の最小」が、copy 腕の実際の値を当てるか。
  python bench/survey.py selftest
      わざと仕込んだ取り違え（腕の名前の付け替え、走り切りの混入、使い回し）を見つけるかの確かめ。

数字の決まり（docs/survey.md 3 章）:
  - 割合には 95% Wilson の幅。比には用事を選び直す bootstrap（2,000 回、種 0）の 95% の幅。
  - 比は 3 つの取り方を並べる。取り方で順位が変わる行は「取り方に弱い」と印を付ける。
  - 終わった件と落ちた件を分けた比も出す（落ちた件の往復は無駄ではなく、やり残しや上限のことがある）。
"""
import argparse
import csv
import glob
import json
import math
import os
import random
import re
import statistics
import sys
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
PF = "/mnt/project-files/agentos"
DEFAULT_ORACLE = os.path.join(REPO, "experiments/approach/results/ledger_oracle147.json")
DEFAULT_RUNS = [os.path.join(PF, "appworld/runs/q35_4b_react_dev.jsonl") + "=react",
                os.path.join(PF, "appworld/runs/q35_4b_react_easy12.jsonl") + "=react"]
DEFAULT_ARMS = os.path.join(PF, "results/arms/*.csv")
DEFAULT_NULL = os.path.join(REPO, "experiments/survey/results/null_agent147.json")


# ---------------------------------------------------------------- 統計

def wilson(k, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (max(0.0, c - h), min(1.0, c + h))


def gmean(xs):
    xs = [x for x in xs if x > 0]
    return math.exp(sum(math.log(x) for x in xs) / len(xs)) if xs else float("nan")


def ratio_stats(pairs, B=2000, seed=0):
    """pairs: [(actual, minimum)]。合計の比、用事ごとの比の中央値、幾何平均と、それぞれの 95% の幅。"""
    pairs = [(a, m) for a, m in pairs if a is not None and m is not None and m > 0]
    if not pairs:
        return None

    def three(ps):
        sa, sm = sum(a for a, _ in ps), sum(m for _, m in ps)
        rs = [a / m for a, m in ps]
        return (sa / sm if sm else float("nan"), statistics.median(rs), gmean(rs))

    point = three(pairs)
    rnd = random.Random(seed)
    boots = [three([pairs[rnd.randrange(len(pairs))] for _ in pairs]) for _ in range(B)]
    ci = []
    for j in range(3):
        v = sorted(b[j] for b in boots if not math.isnan(b[j]))
        ci.append((v[int(0.025 * len(v))], v[int(0.975 * len(v)) - 1]) if v else (float("nan"),) * 2)
    return {"n": len(pairs), "sum_actual": sum(a for a, _ in pairs), "sum_min": sum(m for _, m in pairs),
            "ratio_of_sums": point[0], "ci_sums": ci[0], "median_ratio": point[1], "ci_median": ci[1],
            "gmean_ratio": point[2], "ci_gmean": ci[2],
            "below_min": sum(1 for a, m in pairs if a < m)}


# ---------------------------------------------------------------- 読み込み

def norm_model(s):
    s = (s or "").lower().replace(".gguf", "")
    return re.sub(r"[^a-z0-9.]", "", s)


def arm_from_name(path):
    b = os.path.basename(path).replace(".jsonl", "")
    b = re.sub(r"^q35_4b_|^q3_30b_a3b_", "", b)
    return b


def load_runs(specs):
    """appworld_run.py の --out の行。spec は path か path=腕。"""
    recs = []
    for spec in specs:
        path, _, arm = spec.partition("=")
        arm = arm or arm_from_name(path)
        stepf = path.replace(".jsonl", ".steps.jsonl")
        first_read = {}
        if os.path.exists(stepf):
            for l in open(stepf):
                if l.strip():
                    s = json.loads(l)
                    if s.get("step") == 1:
                        first_read[s["id"]] = s.get("read_tokens")
        for l in open(path):
            if not l.strip():
                continue
            r = json.loads(l)
            tp = r.get("tests_passed")
            tpk = tpn = None
            if tp and "/" in str(tp):
                tpk, tpn = (int(x) for x in str(tp).split("/"))
            rec = {
                "task_id": r["id"], "arm": arm, "source": os.path.basename(path),
                "rounds": r.get("steps"), "written": r.get("written_tokens"),
                "read_total": r.get("read_tokens"),
                "new_read": (r["read_tokens"] - r["cached_tokens"]) if r.get("read_tokens") is not None else None,
                "api_calls": r.get("api_calls"), "seconds": r.get("seconds"),
                "read_ms": r.get("read_ms"), "write_ms": r.get("write_ms"), "exec_ms": r.get("exec_ms"),
                "replayed_steps": r.get("replayed_steps") or 0, "replayed_ms": r.get("replayed_ms") or 0.0,
                "first_read": first_read.get(r["id"]),
                "tests_k": tpk, "tests_n": tpn, "stop": r.get("stop"),
                # 採点（appworld_run.py の finished は evaluate_task の合否）と、走り切り（complete_task を呼んだ）を分ける
                "graded": r.get("finished") if "finished" in r and tp is not None else None,
                "ran_through": r.get("called_complete"),
            }
            recs.append(rec)
    return recs


def load_arms(pattern):
    rows = []
    for f in sorted(glob.glob(pattern)):
        for r in csv.DictReader(open(f, newline="")):
            r["_file"] = os.path.basename(f)
            rows.append(r)
    return rows


def fp_rec(r):
    return (r["task_id"], r["rounds"], r["new_read"])


def fp_arm(r):
    try:
        return (r["task_id"], int(r["rounds"]), int(r["new_read_tokens"]))
    except (ValueError, KeyError, TypeError):
        return None


# ---------------------------------------------------------------- 帳簿

ROWS = [
    # 行の名前, 実際の取り出し, 最小の取り出し
    ("rounds(最小=1)", lambda r, o: r["rounds"], lambda r, o: 1),
    ("rounds(最小=アプリ数+1)", lambda r, o: r["rounds"], lambda r, o: (o.get("apps") or 0) + 1),
    ("written_tokens", lambda r, o: r["written"], lambda r, o: o.get("write_tokens")),
    ("new_read_tokens(最小=説明)", lambda r, o: r["new_read"], lambda r, o: o.get("doc_tokens")),
    ("new_read_tokens(最小=説明+最初の依頼)", lambda r, o: r["new_read"],
     lambda r, o: (o.get("doc_tokens") or 0) + (r["first_read"] or 0) if r["first_read"] else None),
    ("read_total_tokens", lambda r, o: r["read_total"], lambda r, o: o.get("doc_tokens")),
    ("api_calls", lambda r, o: r["api_calls"], lambda r, o: o.get("api_calls")),
    # 費用（API の値付けの形。新しく読む 1、使い回しの読み 0.1、書く 5。手元の箱では秒の行を見る）
    ("cost(読む1:使い回し0.1:書く5)",
     lambda r, o: (r["new_read"] or 0) + 0.1 * ((r["read_total"] or 0) - (r["new_read"] or 0)) + 5 * (r["written"] or 0),
     lambda r, o: (o.get("doc_tokens") or 0) + 5 * (o.get("write_tokens") or 0) if o.get("write_tokens") is not None else None),
]


def rates(recs):
    """その箱で測った速さ（トークン毎秒）。最小の秒を出すのに使う。"""
    w = sum(r["written"] or 0 for r in recs)
    wms = sum(r["write_ms"] or 0 for r in recs)
    nr = sum(r["new_read"] or 0 for r in recs)
    rms = sum(r["read_ms"] or 0 for r in recs)
    return (w / (wms / 1000) if wms else None, nr / (rms / 1000) if rms else None)


def min_seconds(r, o, wrate, rrate, with_prompt):
    if not (wrate and rrate) or o.get("write_tokens") is None:
        return None
    if with_prompt and not r["first_read"]:
        return None  # 往復ごとの記録がない回は、最初の依頼の大きさが分からない
    read = (o.get("doc_tokens") or 0) + (r["first_read"] if with_prompt else 0)
    return o["write_tokens"] / wrate + read / rrate + (r["exec_ms"] or 0) / 1000


def ledger(recs, oracle, null=None):
    out = {"n_records": len(recs)}
    recs = [r for r in recs if r["task_id"] in oracle and oracle[r["task_id"]].get("oracle_done")]
    out["n_with_oracle"] = len(recs)
    wrate, rrate = rates(recs)
    out["rates_tok_s"] = {"write": wrate, "new_read": rrate}
    rows = {}
    groups = {"all": recs, "graded_pass": [r for r in recs if r["graded"]],
              "graded_fail": [r for r in recs if r["graded"] is False]}
    for g, rs in groups.items():
        rows[g] = {}
        for name, fa, fm in ROWS:
            rows[g][name] = ratio_stats([(fa(r, oracle[r["task_id"]]), fm(r, oracle[r["task_id"]])) for r in rs])
        for wp in (False, True):
            key = "seconds(最小=説明+書く%s)" % ("+最初の依頼" if wp else "")
            pairs = []
            for r in rs:
                sec = r["seconds"]
                if sec is not None and r["replayed_ms"]:
                    sec = sec + r["replayed_ms"] / 1000  # 使い回した往復の時間を戻す（記録の秒には入っていない）
                pairs.append((sec, min_seconds(r, oracle[r["task_id"]], wrate, rrate, wp)))
            rows[g][key] = ratio_stats(pairs)
    out["rows"] = rows
    k = sum(1 for r in recs if r["graded"])
    n = sum(1 for r in recs if r["graded"] is not None)
    rt = sum(1 for r in recs if r["ran_through"])
    tk = sum(r["tests_k"] or 0 for r in recs)
    tn = sum(r["tests_n"] or 0 for r in recs)
    out["done"] = {"graded_pass": k, "graded_n": n, "wilson": wilson(k, n),
                   "ran_through": rt, "ran_through_not_graded_pass": rt - sum(1 for r in recs if r["ran_through"] and r["graded"]),
                   "checks_passed": tk, "checks_total": tn, "checks_wilson": wilson(tk, tn),
                   "fail_by_one_check": sum(1 for r in recs if r["graded"] is False and r["tests_n"] and r["tests_n"] - r["tests_k"] == 1)}
    # 何もしない腕（experiments/survey/null_agent.py）を床にした確かめの通過。床より上の分だけが腕の仕事
    if null:
        nk = sum(null[r["task_id"]]["passes"] for r in recs if r["task_id"] in null and r["tests_n"])
        nt = sum(r["tests_n"] for r in recs if r["task_id"] in null and r["tests_n"])
        tk2 = sum(r["tests_k"] for r in recs if r["task_id"] in null and r["tests_n"])
        out["done"]["null_checks_passed"] = nk
        out["done"]["checks_above_null"] = (tk2 - nk) / (nt - nk) if nt > nk else None
        out["done"]["fail_by_one_not_null_level"] = sum(
            1 for r in recs if r["graded"] is False and r["tests_n"] and r["tests_n"] - r["tests_k"] == 1
            and r["task_id"] in null and r["tests_k"] > null[r["task_id"]]["passes"])
    # 時間の内訳（Amdahl の分け前）: どの行を最小にすると、秒がどれだけ縮むか
    tot = sum((r["read_ms"] or 0) + (r["write_ms"] or 0) + (r["exec_ms"] or 0) for r in recs)
    if tot:
        out["time_share"] = {"read": sum(r["read_ms"] or 0 for r in recs) / tot,
                             "write": sum(r["write_ms"] or 0 for r in recs) / tot,
                             "exec": sum(r["exec_ms"] or 0 for r in recs) / tot}
    # 取り方に弱い行: 3 つの取り方で、行の順位が変わるか
    allrows = {n_: v for n_, v in rows["all"].items() if v}
    orders = {}
    for j, key in enumerate(("ratio_of_sums", "median_ratio", "gmean_ratio")):
        orders[key] = [n_ for n_, _ in sorted(allrows.items(), key=lambda kv: -kv[1][key])]
    out["rank_by_aggregation"] = orders
    return out


# ---------------------------------------------------------------- 取り違えの点検

def audit(recs, arms, oracle=None):
    findings = []

    def add(kind, detail, n=1):
        findings.append({"kind": kind, "detail": detail, "n": n})

    # A1 同じ用事・同じ数字の指紋が、違う腕の名前で出てくる（名前の付け替え、記録の使い回し）
    by_fp = defaultdict(set)
    secs = defaultdict(set)
    for r in recs:
        by_fp[fp_rec(r)].add(("jsonl", r["source"], r["arm"]))
        secs[fp_rec(r)].add(r["seconds"])
    for a in arms:
        f = fp_arm(a)
        if f:
            by_fp[f].add(("csv", a["_file"], a["arm"]))
    pairs, same_path = Counter(), Counter()
    for f, labs in by_fp.items():
        names = {lab[2] for lab in labs}
        if len(names) > 1:
            key = tuple(sorted("%s:%s" % (lab[1], lab[2]) for lab in labs))
            # 記録どうしで秒が違えば、別に回して同じ道筋になった（腕がその用事で効かなかった）。秒まで同じか表の行なら写し
            if all(lab[0] == "jsonl" for lab in labs) and len(secs[f]) == len([l for l in labs]):
                same_path[key] += 1
            else:
                pairs[key] += 1
    for labs, n in pairs.most_common():
        add("A1 同じ回が違う腕の名前で載っている（名前の付け替えか写し）", " = ".join(labs), n)
    for labs, n in same_path.most_common():
        add("A1b 別に回したが同じ道筋（その用事では腕の違いが効いていない。差の数えでは 0）", " = ".join(labs), n)

    # A2 同じ腕の名前・同じ用事・同じモデルで、数字か合否が違う（温度 0 なら設定の違い。混ぜて数えられない）
    groups = defaultdict(list)
    for a in arms:
        groups[(a["task_id"], a["arm"], norm_model(a.get("model")))].append(a)
    diff = defaultdict(lambda: [0, 0])
    for k, rs in groups.items():
        fps = {(r["rounds"], r["new_read_tokens"]) for r in rs}
        if len(fps) > 1:
            files = tuple(sorted({r["_file"] for r in rs}))
            diff[(k[1],) + files][0] += 1
            if len({r["finished"] for r in rs}) > 1:
                diff[(k[1],) + files][1] += 1
    for k, (n, nf) in diff.items():
        add("A2 同じ腕の名前で数字が違う（設定が違う回を同じ名前で呼んでいる）",
            "腕 %s、%s。数字が違う用事 %d、合否まで違う用事 %d" % (k[0], " と ".join(k[1:]), n, nf), n)

    # A3 合わせた表で、モデル名の書き方だけが違う同じ回が二重に入る
    keyset = defaultdict(set)
    for a in arms:
        keyset[(a["task_id"], a["arm"], a.get("run"))].add(a.get("model"))
    dup = [k for k, ms in keyset.items() if len(ms) > 1 and len({norm_model(m) for m in ms}) == 1]
    if dup:
        add("A3 モデル名の書き方違いで二重に数える行（arms_rows.py の merge の鍵）", "%d 行。例 %s" % (len(dup), dup[0]), len(dup))

    # A4 記録の使い回し（replayed_steps）。腕の名前が札に入る前（PR #305 前）の回は腕の取り違えの疑い
    for r in recs:
        if r["replayed_steps"]:
            add("A4 往復を記録から使い回した回（秒が実際より短い。腕が同じかは札で確かめる）",
                "%s %s: %d 往復、%.0f 秒分" % (r["source"], r["task_id"], r["replayed_steps"], r["replayed_ms"] / 1000))

    # A5 採点と確かめの通過数が食い違う / 走り切りを終わったと数えうる
    for r in recs:
        if r["graded"] is not None and r["tests_n"]:
            full = r["tests_k"] == r["tests_n"]
            if bool(r["graded"]) != full:
                add("A5 finished と tests_passed が食い違う", "%s %s" % (r["source"], r["task_id"]))
    rt_not = sum(1 for r in recs if r["ran_through"] and r["graded"] is False)
    if rt_not:
        add("A6 走り切ったが採点で落ちた回（走り切りで数えると終わったに化ける）",
            "%d / %d 回" % (rt_not, sum(1 for r in recs if r["ran_through"])), rt_not)
    if oracle:
        lit = [v.get("literal_reuse") for v in oracle.values() if v.get("literal_reuse") is not None]
        if lit:
            add("A6 帳簿の列 literal_reuse は走り切り（task_completed）で、採点ではない",
                "走り切り %d / %d。採点の数は別に要る（approach 9.3 の訂正では 16/98）" % (sum(lit), len(lit)), sum(lit))

    # A7 比べる腕どうしで用事の集合が違う
    sets = defaultdict(set)
    for a in arms:
        sets[(a["_file"], a["arm"])].add(a["task_id"])
    byfile = defaultdict(list)
    for (f, arm), s in sets.items():
        byfile[f].append((arm, s))
    for f, lst in byfile.items():
        if len(lst) > 1:
            allids = set().union(*(s for _, s in lst))
            short = [(arm, len(s)) for arm, s in lst if s != allids]
            if short:
                add("A7 同じ表の中で腕ごとに用事の集合が違う（比べるのは共通の用事だけ）",
                    "%s: 全 %d 件、%s" % (f, len(allids), ", ".join("%s %d 件" % x for x in short)), len(short))

    return findings


# ---------------------------------------------------------------- BFCL の較正

def bfcl_calib(run_dir, tok_path, data_dir):
    sys.path.insert(0, HERE)
    os.environ.setdefault("BENCH_DATA", data_dir)
    import bfcl  # noqa
    from tokenizers import Tokenizer
    tok = Tokenizer.from_file(tok_path)
    ntok = lambda s: len(tok.encode(s).ids)
    res = {}
    for subset in ("simple", "multiple", "parallel", "parallel_multiple"):
        gt = {q["id"]: q["answer"] for q in bfcl.load(subset)}
        per = {}
        for arm in ("plain", "copy", "numcopy"):
            p = os.path.join(run_dir, "%s-%s.jsonl" % (arm, subset))
            if not os.path.exists(p):
                continue
            per[arm] = {r["id"]: r for r in (json.loads(l) for l in open(p) if l.strip()) if r.get("rep", 0) == 0}
        if "plain" not in per:
            continue
        ids = sorted(set.intersection(*(set(v) for v in per.values())))
        mins_full, mins_val = [], []
        for i in ids:
            a = gt.get(i) or []
            calls_full, vals = [], []
            for call in a:
                for fn, args in call.items():
                    first = {k: (v[0] if isinstance(v, list) and v else v) for k, v in args.items()}
                    calls_full.append(json.dumps({"name": fn, "arguments": first}, ensure_ascii=False))
                    vals += [json.dumps(v, ensure_ascii=False) for v in first.values() if v != ""]
            mins_full.append(ntok("".join(calls_full)))
            mins_val.append(ntok(" ".join(vals)) + len(a))  # 値 + どの関数かを選ぶ 1 トークン
        row = {"n": len(ids), "min_full_json": sum(mins_full) / len(ids), "min_values": sum(mins_val) / len(ids)}
        for arm, v in per.items():
            row[arm + "_gen"] = sum(v[i]["gen_tok"] for i in ids) / len(ids)
            k = sum(1 for i in ids if v[i]["ok"])
            row[arm + "_acc"] = (k, len(ids), wilson(k, len(ids)))
        row["pred_ceiling_full"] = row["plain_gen"] / row["min_full_json"]
        row["pred_ceiling_values"] = row["plain_gen"] / row["min_values"]
        if "copy_gen" in row:
            row["realized_copy"] = row["plain_gen"] / row["copy_gen"]
            row["realized_over_ceiling_values"] = row["realized_copy"] / row["pred_ceiling_values"]
        res[subset] = row
    return res


# ---------------------------------------------------------------- 自己点検

def selftest():
    oracle = {"t_1": {"oracle_done": True, "apps": 1, "write_tokens": 100, "doc_tokens": 1000, "api_calls": 10,
                      "literal_reuse": True},
              "t_2": {"oracle_done": True, "apps": 1, "write_tokens": 100, "doc_tokens": 1000, "api_calls": 10,
                      "literal_reuse": True}}
    base = dict(rounds=5, written=400, read_total=50000, new_read=6000, api_calls=12, seconds=100.0, read_ms=40000,
                write_ms=50000, exec_ms=100, replayed_steps=0, replayed_ms=0.0, first_read=3000, tests_k=1, tests_n=2,
                stop="complete_task", graded=False, ran_through=True)
    recs = [dict(base, task_id="t_1", arm="plain", source="plain.jsonl"),
            dict(base, task_id="t_2", arm="plain", source="plain.jsonl", tests_k=2, graded=True)]
    # 仕込み 1: 同じ回を pager と名付けた（PR #305 の形）
    recs.append(dict(recs[0], arm="pager", source="pager.jsonl", replayed_steps=5, replayed_ms=60000.0))
    # 仕込み 2: 合わせた表にモデル名の書き方違いで同じ回
    arms = [{"task_id": "t_1", "arm": "react", "model": "Qwen3.5-4B-Q4_K_M", "run": "r", "rounds": "5",
             "new_read_tokens": "6000", "finished": "0", "_file": "a.csv"},
            {"task_id": "t_1", "arm": "react", "model": "qwen3.5-4b-q4_k_m", "run": "r", "rounds": "5",
             "new_read_tokens": "6000", "finished": "0", "_file": "b.csv"},
            # 仕込み 3: 同じ名前で設定の違う回
            {"task_id": "t_1", "arm": "react", "model": "qwen3.5-4b-q4_k_m", "run": "r2", "rounds": "6",
             "new_read_tokens": "6100", "finished": "1", "_file": "c.csv"}]
    f = audit(recs, arms, oracle)
    kinds = {x["kind"][:2] for x in f}
    need = {"A1", "A2", "A3", "A4", "A6"}
    L = ledger(recs[:2], oracle)
    ok = need <= kinds and L["done"]["graded_pass"] == 1 and L["done"]["ran_through"] == 2
    # 仕込み 4: お手本を実際として通すと比は 1
    o_as = [dict(base, task_id="t_1", arm="oracle", source="o", rounds=1, written=100, new_read=1000,
                 read_total=1000, api_calls=10, graded=True)]
    L2 = ledger(o_as, oracle)
    ok = ok and abs(L2["rows"]["all"]["written_tokens"]["ratio_of_sums"] - 1) < 1e-9
    print("selftest:", "ok" if ok else "NG", sorted(kinds), L["done"])
    return 0 if ok else 1


# ---------------------------------------------------------------- 表示

def fmt_ci(ci):
    return "%.2f〜%.2f" % ci


def print_ledger(L):
    print("記録 %d 件（お手本で終わる用事 %d 件）" % (L["n_records"], L["n_with_oracle"]))
    d = L["done"]
    print("終わった（採点） %d/%d、95%% %.0f〜%.0f%%。走り切った %d（うち採点で落ちた %d）。確かめの通過 %d/%d（%.0f〜%.0f%%）。確かめ 1 つだけで落ちた %d 件" % (
        d["graded_pass"], d["graded_n"], 100 * d["wilson"][0], 100 * d["wilson"][1], d["ran_through"],
        d["ran_through_not_graded_pass"], d["checks_passed"], d["checks_total"], 100 * d["checks_wilson"][0],
        100 * d["checks_wilson"][1], d["fail_by_one_check"]))
    if "null_checks_passed" in d:
        print("何もしない腕の通過 %d。床より上の通過率 %.0f%%。確かめ 1 つで落ちたうち、何もしない腕より多く通した件 %d" % (
            d["null_checks_passed"], 100 * (d["checks_above_null"] or 0), d["fail_by_one_not_null_level"]))
    if "time_share" in L:
        t = L["time_share"]
        print("秒の内訳: 読む %.1f%%、書く %.1f%%、道具 %.2f%%" % (100 * t["read"], 100 * t["write"], 100 * t["exec"]))
    for g, rows in L["rows"].items():
        print("\n[%s]" % g)
        print("| 行 | n | 合計の比 (95%) | 中央値の比 (95%) | 幾何平均 (95%) | 最小を下回る |")
        print("|---|---|---|---|---|---|")
        for name, v in rows.items():
            if not v:
                continue
            print("| %s | %d | %.2f (%s) | %.2f (%s) | %.2f (%s) | %d |" % (
                name, v["n"], v["ratio_of_sums"], fmt_ci(v["ci_sums"]), v["median_ratio"], fmt_ci(v["ci_median"]),
                v["gmean_ratio"], fmt_ci(v["ci_gmean"]), v["below_min"]))
    print("\n取り方ごとの順位:")
    for k, o in L["rank_by_aggregation"].items():
        print(" ", k, " > ".join(o))


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd")
    for c in ("ledger", "audit"):
        p = sub.add_parser(c)
        p.add_argument("--runs", nargs="*", default=DEFAULT_RUNS)
        p.add_argument("--oracle", default=DEFAULT_ORACLE)
        p.add_argument("--arms", default=DEFAULT_ARMS)
        p.add_argument("--null", default=DEFAULT_NULL)
        p.add_argument("--json")
    p = sub.add_parser("bfcl")
    p.add_argument("--run-dir", required=True)
    p.add_argument("--tokenizer", required=True)
    p.add_argument("--data", default=os.path.expanduser("~/w/data"))
    p.add_argument("--json")
    sub.add_parser("selftest")
    a = ap.parse_args()
    if a.cmd == "selftest":
        sys.exit(selftest())
    if a.cmd == "bfcl":
        res = bfcl_calib(a.run_dir, a.tokenizer, a.data)
        print(json.dumps(res, ensure_ascii=False, indent=1))
        if a.json:
            json.dump(res, open(a.json, "w"), ensure_ascii=False, indent=1)
        return
    oracle = json.load(open(a.oracle))
    recs = load_runs(a.runs)
    if a.cmd == "ledger":
        null = json.load(open(a.null)) if a.null and os.path.exists(a.null) else None
        L = ledger(recs, oracle, null)
        print_ledger(L)
        if a.json:
            json.dump(L, open(a.json, "w"), ensure_ascii=False, indent=1)
    elif a.cmd == "audit":
        arms = load_arms(a.arms)
        f = audit(recs, arms, oracle)
        for x in f:
            print("- [%s] %s（%d）" % (x["kind"], x["detail"], x["n"]))
        if a.json:
            json.dump(f, open(a.json, "w"), ensure_ascii=False, indent=1)
    else:
        ap.print_help()


if __name__ == "__main__":
    main()
