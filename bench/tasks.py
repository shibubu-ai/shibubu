"""課題ごとの読み込み・採点・集計。新しい課題はここにクラスを足す。"""
import json, os, re, string, collections, statistics, urllib.request, zipfile
import bfcl as _bfcl


# どの種目でも同じ列 (spec スレッドとの取り決め):
#   正解、往復数、読んだトークン、書いたトークン、読む時間、書く時間、道具の実行時間、合計時間
COLS = ("turns", "prompt_tok", "gen_tok", "prompt_ms", "gen_ms", "tool_ms", "ms", "fwd")


def common(rows):
    n = max(1, len(rows))
    c = sum(bool(r["ok"]) for r in rows)
    out = {"n": len(rows), "correct": c, "acc": round(c / n, 4), "ci95": wilson(c, len(rows))}
    for k in COLS + ("draft_n", "draft_accepted"):
        out[k] = _mean(rows, k)
    ms = sorted(r["ms"] for r in rows if isinstance(r.get("ms"), (int, float)))
    out["ms_median"] = round(statistics.median(ms), 1) if ms else None  # P18: 平均だけでなく中央値も
    mx = [r.get("max_ctx_tok") or r.get("prompt_tok") for r in rows if isinstance(r.get("max_ctx_tok") or r.get("prompt_tok"), (int, float))]
    out["max_ctx_tok"] = max(mx) if mx else None  # P17: 1 件で使った文脈の最大
    return out


def split_of(qid):
    """問題を調整用 (dev, 約 25%) と評価用 (test) に決まった形で分ける。id のハッシュだけで決まり、誰が回しても同じ。
    試作の形式・文法・プロンプトを直すときは dev の問題だけを見る。表に載せる数字は test。"""
    import hashlib
    return "dev" if int(hashlib.sha256(str(qid).encode()).hexdigest(), 16) % 4 == 0 else "test"


def seen_ids():
    """試作を直すときに中身を見てしまった評価用の問題。test から外す (bench/seen.txt に 1 行 1 id、# 以降は理由)。"""
    p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "seen.txt")
    return {l.split("#")[0].strip() for l in open(p) if l.split("#")[0].strip()} if os.path.exists(p) else set()


_LEAK = {}


def _qtext(r):
    if "question" in r and isinstance(r["question"], list):
        return " ".join(m["content"] for m in r["question"][0] if m.get("role") == "user")
    return r.get("input", "")


def leaked(rows):
    """dev と test の両方に、同じ (または 13 語以上一致する) 問題文がある問題の id。
    BFCL は分類をまたいで同じ質問が入っている (implementer 4 が guard.py で見つけた: dev 298 問のうち 35 問)。
    dev を見て直すと test の一部を見たことになるので、重なる問題は dev からも test からも外す。"""
    key = tuple(sorted(r["id"] for r in rows[:3]))
    if key in _LEAK:
        return _LEAK[key]
    import guard
    dev = [(r["id"], guard.grams(_qtext(r)), " ".join(guard.words(_qtext(r)))) for r in rows if split_of(r["id"]) == "dev"]
    test = [(r["id"], guard.grams(_qtext(r)), " ".join(guard.words(_qtext(r)))) for r in rows if split_of(r["id"]) == "test"]
    dev_g = {}
    for i, g, t in dev:
        for x in g | {t}:
            dev_g.setdefault(x, set()).add(i)
    out = set()
    for i, g, t in test:
        hit = set().union(*(dev_g.get(x, set()) for x in g | {t}))
        if hit:
            out.add(i); out |= hit
    _LEAK[key] = out
    return out


def pick(rows, split, limit, leak=()):
    seen = seen_ids() if split == "test" else set()
    if split in ("dev", "test"):
        seen = seen | set(leak)
    rows = [r for r in rows if (split in (None, "all") or split_of(r["id"]) == split) and r["id"] not in seen]
    if limit and limit < len(rows):
        rows = [rows[i * len(rows) // limit] for i in range(limit)]
    return rows


def wilson(c, n, z=1.96):
    """正解率の 95% の幅 (Wilson)。少ない問題数の結果に必ず付ける。"""
    if not n:
        return (0.0, 0.0)
    p = c / n
    d = 1 + z * z / n
    m = (p + z * z / (2 * n)) / d
    h = z * ((p * (1 - p) / n + z * z / (4 * n * n)) ** 0.5) / d
    return (round(m - h, 4), round(m + h, 4))


def pass_k(rows):
    """--repeat k のとき: pass^k (k 回とも正解した問題の割合、MCPMark と同じ) と pass@k (1 回でも正解)。"""
    by = {}
    for r in rows:
        by.setdefault(r["id"], []).append(bool(r["ok"]))
    k = max((len(v) for v in by.values()), default=1)
    if k <= 1:
        return {}
    n = len(by)
    return {"k": k, "n_q": n, "pass_all": sum(all(v) for v in by.values()), "pass_any": sum(any(v) for v in by.values())}


def _mean(rows, k):
    xs = [r[k] for r in rows if isinstance(r.get(k), (int, float))]
    return round(sum(xs) / len(xs), 2) if xs else None


class BFCL:
    """BFCL v3 非 live。正しさ = AST 判定の正解率。速さ = 1 問の生成トークン、読み込みトークン、時間。"""
    SUBSETS = _bfcl.SUBSETS
    METHOD = "bfcl"
    CTX = 8192

    @staticmethod
    def load(sub, limit, split):
        return pick(_bfcl.load(sub), split, limit, BFCL.leak())

    @staticmethod
    def leak():
        """分類をまたいで、dev と test に同じ問題文がある問題 (両側から外す)。"""
        return leaked([q for s in _bfcl.SUBSETS for q in _bfcl.load(s)])

    @staticmethod
    def prepare(q):
        return q

    @staticmethod
    def score(q, out):
        if "error" in out:
            return False, "variant error", {}
        ok, why = _bfcl.score(q, out.get("calls") or [])
        return ok, why, {"calls": out.get("calls")}

    @staticmethod
    def summarize(rows):
        return {}

    @staticmethod
    def fmt(s):
        return "%3d/%-3d (%.1f%%)  gen %5s tok  prompt %6s tok  %7s ms" % (s["correct"], s["n"], 100 * s["acc"], s["gen_tok"], s["prompt_tok"], s["ms"])


# ---------------------------------------------------------------- LongBench (KV の試作用)

LB_URL = "https://huggingface.co/datasets/THUDM/LongBench/resolve/main/data.zip"
DATA = os.environ.get("BENCH_DATA", os.path.expanduser("~/w/data"))


def _lb(sub):
    d = os.path.join(DATA, "longbench")
    p = os.path.join(d, "data", sub + ".jsonl")
    if not os.path.exists(p):
        os.makedirs(d, exist_ok=True)
        z = os.path.join(d, "data.zip")
        if not os.path.exists(z):
            urllib.request.urlretrieve(LB_URL, z)
        zipfile.ZipFile(z).extract("data/%s.jsonl" % sub, d)
    return [json.loads(l) for l in open(p)]


def _norm_answer(s):
    s = s.lower()
    s = "".join(ch for ch in s if ch not in set(string.punctuation))
    s = re.sub(r"\b(a|an|the)\b", " ", s)
    return " ".join(s.split())


def qa_f1(pred, gt):
    """LongBench の qa_f1_score と同じ (SQuAD 型の語の F1)。"""
    p, g = _norm_answer(pred).split(), _norm_answer(gt).split()
    common = collections.Counter(p) & collections.Counter(g)
    same = sum(common.values())
    if same == 0:
        return 0.0
    pr, rc = same / len(p), same / len(g)
    return 2 * pr * rc / (pr + rc)


LB_PROMPT = {  # LongBench 公式の dataset2prompt と同じ文面
    "2wikimqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "musique": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
    "hotpotqa": "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n{context}\n\nAnswer the question based on the given passages. Only give me the answer and do not output any other words.\n\nQuestion: {input}\nAnswer:",
}


class LongQA:
    """LongBench の複数文書 QA (2wikimqa, musique, hotpotqa)。CacheBlend などが使う課題。
    正しさ = 公式と同じ F1 (答えの候補の最大)。速さ = 最初のトークンまで (ttft_ms)、作り置きの時間 (prep_ms)。
    q には文書を分けた docs (["Passage 1:\\n...", ...])、question、prompt (基準が読む全文) が入る。
    KV の試作は docs を別々に作り置きして継ぎ足し、prompt と同じ答えが出るかを競う。"""
    SUBSETS = ["2wikimqa", "musique", "hotpotqa"]
    METHOD = "longqa"
    CTX = 20480
    ENGINE_EXTRA = ["--cache-ram", "0"]  # 前の問題の KV を RAM に持たない (問題ごとに文書が違うので効かず、長い問題でメモリがあふれる。KV 担当の指摘)
    MAX_TOK = int(os.environ.get("BENCH_LONGQA_MAX_CHARS", "60000"))  # 文字数の上限 (CPU で回すため)

    @classmethod
    def load(cls, sub, limit, split):
        rows = _lb(sub)
        for i, r in enumerate(rows):
            r["id"] = "%s_%d" % (sub, i); r["subset"] = sub  # 長さで外す前に id を振る (外し方で id が変わらないように)
        rows = [r for r in rows if len(r["context"]) <= cls.MAX_TOK]
        return pick(rows, split, limit)

    @staticmethod
    def prepare(r):
        docs = [d.strip() for d in re.split(r"\n(?=Passage \d+:\n)", r["context"]) if d.strip()]
        user = LB_PROMPT[r["subset"]].format(context=r["context"], input=r["input"])
        head, tail = LB_PROMPT[r["subset"]].split("{context}")
        return {"id": r["id"], "docs": docs, "question": r["input"],
                "head": "<|im_start|>user\n" + head, "tail": tail.format(input=r["input"]) + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n",
                "prompt": "<|im_start|>user\n" + user + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n", "max_new": 32}

    @staticmethod
    def score(r, out):
        if "error" in out:
            return False, "variant error", {"f1": 0.0}
        f1 = max(qa_f1(out.get("answer", ""), a) for a in r["answers"])
        return f1 >= 0.5, "", {"f1": round(f1, 4), "answer": out.get("answer", "")[:200]}

    @staticmethod
    def summarize(rows):
        return {"f1": round(100 * sum(r.get("f1", 0) for r in rows) / max(1, len(rows)), 2),
                "ttft_ms": _mean(rows, "ttft_ms"), "prep_ms": _mean(rows, "prep_ms")}

    @staticmethod
    def fmt(s):
        return "F1 %5.1f  (>=0.5: %d/%d)  ttft %7s ms  prep %7s ms  prompt %7s tok" % (s["f1"], s["correct"], s["n"], s["ttft_ms"], s["prep_ms"], s["prompt_tok"])


# ---------------------------------------------------------------- 生成の一致と速さ (MoE の置き方、KV の量子化の試作用)

class Gen:
    """同じ入力で貪欲に 128 トークン生成し、plain と同じトークン列か (出力を変えないか) と、毎秒のトークン数を見る。
    入力は BFCL simple の質問 (公開データ) を使う。plain の出力を基準として runs/ の最新から読む。"""
    SUBSETS = ["bfcl_prompts"]
    METHOD = "gen"
    CTX = 4096
    N = 128

    @staticmethod
    def load(sub, limit, split):
        qs = pick(_bfcl.load("simple"), split, limit or 20, BFCL.leak())
        return [{"id": q["id"], "subset": sub, "prompt": "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % q["question"][0][-1]["content"]} for q in qs]

    @staticmethod
    def prepare(q):
        return {"id": q["id"], "prompt": q["prompt"], "n": Gen.N}

    _ref = {}

    @classmethod
    def score(cls, q, out):
        if "error" in out:
            return False, "variant error", {}
        toks = out.get("tokens") or []
        ref = cls._ref.get(q["id"])
        if ref is None:  # plain が最初に回るので、それを基準にする
            cls._ref[q["id"]] = toks
            return True, "reference", {"match": 1.0}
        same = 0
        for a, b in zip(toks, ref):
            if a != b:
                break
            same += 1
        return same == len(ref), "", {"match": round(same / max(1, len(ref)), 4)}

    @staticmethod
    def summarize(rows):
        return {"match": _mean(rows, "match"), "tok_s": _mean(rows, "tok_s")}

    @staticmethod
    def fmt(s):
        return "same as plain %d/%d  prefix match %.3f  %6s tok/s" % (s["correct"], s["n"], s["match"] or 0, s["tok_s"])


BENCHES = {"bfcl": BFCL, "longqa": LongQA, "gen": Gen}


# ---------------------------------------------------------------- AppWorld (用事が終わる割合)

class AppWorldBench:
    """AppWorld。実行は spec スレッドの experiments/person-yardstick/appworld_run.py (公式 ReAct コードエージェントの写し) に任せる。
    試作は OpenAI 互換の口を 1 つ出す: メソッド appworld_base_url(self) -> "http://.../v1"。
    plain は llama-server の口そのもの。murasaki の腕 (短い形式、KV 差し込み) は、その口の後ろで層を替えた代理を立てる。
    分け方は AppWorld 公式のものを使う: --split dev → dev (調整用)、test → test_normal (合計点だけ見る)。
    課題文や解は記録しない (appworld_run.py も数字だけを書く)。
    環境変数: BENCH_APPWORLD_DIR (./data のある場所)、BENCH_APPWORLD_PROMPT (公式の instructions.txt)。"""
    SUBSETS = ["appworld"]
    METHOD = "appworld_base_url"
    CTX = 32768
    RUNNER = True
    ENGINE_EXTRA = ["--reasoning", "off"]  # spec スレッドの回 (APPWORLD.md) と同じ: 考える欄なし

    @staticmethod
    def run_all(v, sub, limit, split, det_path, run_id):
        import subprocess
        here = os.path.dirname(os.path.abspath(__file__))
        tool = os.path.join(here, "..", "experiments", "person-yardstick", "appworld_run.py")
        wd = os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld"))
        aw_split = {"dev": "dev", "test": "test_normal"}.get(split, split)
        out = det_path + ".aw.jsonl"
        cmd = [os.environ.get("BENCH_APPWORLD_PYTHON", os.path.join(wd, "venv", "bin", "python3")), tool, "--base-url", v.appworld_base_url(), "--split", aw_split, "--out", out, "--resume", "--steps-out", out + ".steps",
               "--experiment", "bench_%s_%s" % (getattr(v, "name", "v"), run_id)]
        if limit:
            cmd += ["--limit", str(limit)]
        if os.environ.get("BENCH_APPWORLD_IDS"):  # 回す前に決まりで選んだ用事 (空白区切り)。--limit/--every より優先
            cmd += ["--ids"] + os.environ["BENCH_APPWORLD_IDS"].split()
        if os.environ.get("BENCH_APPWORLD_EVERY"):  # 3 なら用事ごとに 1 つ目の変形だけ (spec の調整用 6 件と同じ選び方)
            cmd += ["--every", os.environ["BENCH_APPWORLD_EVERY"]]
        if os.environ.get("BENCH_TOOL_DELAY_MS"):  # 道具の遅さの段 (0 と、公開値から取った 2〜3 段で回す)
            cmd += ["--tool-delay-ms", os.environ["BENCH_TOOL_DELAY_MS"]]
        if os.environ.get("BENCH_APPWORLD_PROMPT"):
            cmd += ["--prompt-file", os.environ["BENCH_APPWORLD_PROMPT"]]
        import engine as E
        if os.environ.get("BENCH_APPWORLD_CACHE", "1") != "0" and E.SAMPLING.get("temperature", 0) == 0:
            # P19: 返事の記録。温度 0、同時 1 のときだけ。札はモデル、エンジンの版、文脈の幅、道具の遅さ (違う設定を混ぜない)
            import run as _run
            info = _run.engine_info(v.e.model)
            tag = "%s|%s|%s|%s|ctx%s|delay%s" % (os.path.basename(v.e.model), info["model_sha_head64m"], info["engine_ver"],
                                              os.environ.get("BENCH_ENGINE_ARGS", ""), AppWorldBench.CTX, os.environ.get("BENCH_TOOL_DELAY_MS", "0"))
            # 腕の名前も札に入れる。代理 (shape 系、pager など) は appworld_run の後ろで依頼を書き換えるので、
            # 札が同じだと腕の回が plain の返事を記録から受け取ってしまう (runner 1、2026-12-01 に見つけた)
            tag += "|arm=%s" % getattr(v, "name", type(v).__module__)
            cmd += ["--cache-dir", os.environ.get("BENCH_APPWORLD_CACHE_DIR", os.path.join(wd, "cache")), "--cache-tag", tag]
        import time as _time
        t0 = _time.time()
        subprocess.run(cmd, cwd=wd, check=False)  # 用事を 1 件ずつ人の合図なしで続けて渡す (appworld_run.py が順に回す)
        wall_ms = (_time.time() - t0) * 1000
        peak = {}
        for l in open(out + ".steps") if os.path.exists(out + ".steps") else []:
            st = json.loads(l)
            peak[st["id"]] = max(peak.get(st["id"], 0), st.get("read_tokens", 0) + st.get("written_tokens", 0))
        rows = []
        for l in open(out) if os.path.exists(out) else []:
            r = json.loads(l)
            rows.append({"id": r["id"], "ok": r["finished"], "why": r.get("stop", ""), "turns": r["steps"],
                         "prompt_tok": r["read_tokens"], "cached_tok": r["cached_tokens"], "gen_tok": r["written_tokens"],
                         "prompt_ms": r["read_ms"], "gen_ms": r["write_ms"], "tool_ms": r["exec_ms"], "ms": r["seconds"] * 1000,
                         "api_calls": r["api_calls"], "called_complete": r["called_complete"], "max_ctx_tok": peak.get(r["id"])})
        busy = sum((r["prompt_ms"] or 0) + (r["gen_ms"] or 0) + (r["tool_ms"] or 0) for r in rows)
        for r in rows:  # 束全体の値を各行に持たせる (SPEC 14 章: 人の合図なしで終えた件数と、何も動いていない時間の割合)
            r["queue_wall_ms"], r["queue_busy_ms"] = wall_ms, busy
        return rows

    @staticmethod
    def summarize(rows):
        w = rows[0]["queue_wall_ms"] if rows else 0
        idle = {"queue_wall_s": round(w / 1000, 1), "idle_pct": round(100 * (1 - rows[0]["queue_busy_ms"] / w), 1) if w else None,
                "done_without_human": sum(bool(r["ok"]) for r in rows)}
        return {**idle, "tgc": round(100 * sum(r["ok"] for r in rows) / max(1, len(rows)), 1), "api_calls": _mean(rows, "api_calls"),
                "claimed": sum(bool(r.get("called_complete")) for r in rows),
                "false_done": sum(bool(r.get("called_complete")) and not r["ok"] for r in rows),  # 終わったと申告したが違っていた
                "cached_tok": _mean(rows, "cached_tok")}

    @staticmethod
    def fmt(s):
        return "TGC %5.1f (%d/%d)  turns %s  read %s tok (cached %s)  write %s tok" % (s["tgc"], s["correct"], s["n"], s["turns"], s["prompt_tok"], s["cached_tok"], s["gen_tok"])


BENCHES["appworld"] = AppWorldBench
