"""記録層。runner が Meter を 1 つ作り、往復ごとに turn()、1 件ごとに task() を呼ぶ。
書式は bench/meter/README.md。属性名は OpenTelemetry の GenAI 規約 (gen_ai.*) に揃え、自前の項目は murasaki.* に置く。
1 行 = 1 イベントの JSONL (bench/results/meter/<run_id>.jsonl)。採点そのものは公式採点器の結果を task() に渡すだけ。"""
import datetime, json, os, subprocess, urllib.request

from . import cost as C

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
OUTDIR = os.path.join(REPO, "bench", "results", "meter")


def _git(*a):
    try:
        return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=30).stdout.strip()
    except Exception:
        return ""


def now():
    return datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds")


def engine_info(url=None, binary="llama-server", **given):
    """エンジンの版と設定。given に書式・並列呼び出し可否・ctx・スレッドなど、runner が知っている値を渡す。
    url があれば llama-server の /props から ctx とチャット書式を、binary --version から版を取れる分だけ足す (失敗しても止めない)。"""
    d = dict(given)
    if url:
        try:
            p = json.load(urllib.request.urlopen(url.rstrip("/") + "/props", timeout=5))
            d.setdefault("ctx", (p.get("default_generation_settings") or {}).get("n_ctx"))
            d.setdefault("build", p.get("build_info"))
            d.setdefault("chat_template_sha", __import__("hashlib").sha1((p.get("chat_template") or "").encode()).hexdigest()[:10])
        except Exception:
            pass
    if "version" not in d:
        try:
            o = subprocess.run([binary, "--version"], capture_output=True, text=True, timeout=10)
            d["version"] = (o.stdout + o.stderr).strip().splitlines()[-1][:120] if (o.stdout + o.stderr).strip() else ""
        except Exception:
            d["version"] = ""
    return d


class Meter:
    def __init__(self, run_id, bench, model, arm, split="", engine=None, price="local", official=None,
                 precheck_path=None, out_dir=OUTDIR, owner="", note="", diagnose=None, baseline_run="", config=None, config_category="", actual=None, config_dir=None):
        """diagnose = 方法の疑いの識別 (diagnose.py) に使う宣言。{"mechanism": {"name": 仕組み名, "counter": "rewinds" か task の extra のキー, "min_fraction": 0.3},
        "parse_validated": 公式のお手本の答えを同じ解析に通して通ったか, "arm_calls_per_turn": 腕が 1 往復に出せる呼び出し数 (1 など),
        "expected_diff": 見込みの差 (率、既定 0.2), "deviations": ["公式条件とのずれ", ...]}。baseline_run = 比べる plain の run 名。
        official = 公式の点数や公式条件 ({"score": 32.1, "source": "...", "scorer": "...", "conditions": "..."})。
        precheck_path = precheck.py が書いた *.precheck.json。有料の price (local 以外) では必須 (無いと止まる)。"""
        self.run_id, self.price_name, self.price = run_id, price, C.PRICES[price]
        if price != "local":
            if not precheck_path or not os.path.exists(precheck_path) or not json.load(open(precheck_path)).get("pass"):
                raise SystemExit("有料の単価 (%s) なのに前検査の合格記録が無い: python3 -m bench.meter.precheck <計画.json> を先に通す" % price)
        cfgh = {}
        if config:  # ベンチの設定 (bench/configs/<config>.json) と実際に使った値の照合 (規則 24)
            from . import config as K
            cfg = K.load(config, config_dir); main = K.load_main(config) if config_dir is None else cfg
            diffs = K.compare(cfg, config_category, actual or {})
            if K.config_hash(cfg) != K.config_hash(main): diffs.append("作業木の設定が main と違う (main を取り込む)")
            cfgh = {"config": config, "config_hash": K.config_hash(cfg), "config_category": config_category, "config_actual": actual or {},
                    "config_main_commit": _git("rev-parse", "--short=10", "origin/main"), "config_match": not diffs, "config_diffs": diffs}
        os.makedirs(out_dir, exist_ok=True)
        self.path = os.path.join(out_dir, run_id + ".jsonl")
        self.cur = None
        head = {"type": "run", "run": run_id, "bench": bench, "model": model, "arm": arm, "split": split, "owner": owner, "note": note,
                "commit": _git("rev-parse", "--short=10", "HEAD"), "commit_dirty": bool(_git("status", "--porcelain")),
                "main_behind": _git("rev-list", "--count", "HEAD..origin/main") or "?",
                "engine": engine or {}, "diagnose": diagnose or {}, "baseline_run": baseline_run, "price": price, **cfgh, "official": official or {}, "at": now()}
        if precheck_path:
            head["precheck"] = os.path.relpath(precheck_path, REPO)
            if os.path.exists(precheck_path):  # 前検査の結果ファイルは git に入れないので、要点を run 行に写す
                pc = json.load(open(precheck_path)); head["precheck_pass"] = pc.get("pass"); head["precheck_items"] = {k: v["msg"] for k, v in pc["items"].items()}
        self._head = head
        self._w(head)

    def _w(self, ev):
        with open(self.path, "a") as f:
            f.write(json.dumps(ev, ensure_ascii=False) + "\n")

    def begin(self, task_id):
        self.cur = {"task": task_id, "turns": [], "rewinds": 0, "rewind_at": []}

    def turn(self, input_tokens, output_tokens, cache_read=None, cache_write=None, ctx_chars=None, tool_ms=None, rewind=False):
        """1 往復。input_tokens = 送った文脈の全部。cache_read/cache_write はエンジンの実測があれば渡す (無ければ推定)。
        rewind = この往復の前に文脈の先頭を変えた (巻き戻し・縮め・差し替え)。"""
        t = self.cur["turns"]
        n = len(t) + 1
        if rewind:
            self.cur["rewinds"] += 1; self.cur["rewind_at"].append(n)
        measured = cache_read is not None
        if not measured:
            prev = (t[-1]["gen_ai.usage.input_tokens"] + t[-1]["gen_ai.usage.output_tokens"]) if t else 0
            cache_read = 0 if (rewind or not t) else min(prev, input_tokens)
            cache_write = input_tokens - cache_read
        elif cache_write is None:
            cache_write = max(0, input_tokens - cache_read)
        ev = {"gen_ai.usage.input_tokens": input_tokens, "gen_ai.usage.output_tokens": output_tokens,
              "gen_ai.usage.cache_read.input_tokens": cache_read, "gen_ai.usage.cache_creation.input_tokens": cache_write,
              "murasaki.cache_measured": measured, "murasaki.rewind": bool(rewind)}
        if ctx_chars is not None: ev["murasaki.ctx_chars"] = ctx_chars
        if tool_ms is not None: ev["murasaki.tool_ms"] = tool_ms
        ev["murasaki.usd"] = round(C.turn_usd(input_tokens, output_tokens, cache_read, cache_write, self.price), 6)
        t.append(ev)
        self._w({"type": "turn", "run": self.run_id, "task": self.cur["task"], "n": n, **ev})

    def end(self, passed, official_scorer, valid=True, invalid_reason="", seconds=None, stop="", extra=None):
        """1 件の結果。passed = 公式採点器の判定 (自前で採点し直さない)。official_scorer = 使った採点器の名前と版。"""
        t = self.cur["turns"]
        tr = [(x["gen_ai.usage.input_tokens"], x["gen_ai.usage.output_tokens"], x["gen_ai.usage.cache_read.input_tokens"],
               x["gen_ai.usage.cache_creation.input_tokens"]) for x in t]
        ev = {"type": "task", "run": self.run_id, "task": self.cur["task"], "passed": bool(passed), "scorer": official_scorer,
              "valid": bool(valid), "invalid_reason": invalid_reason, "turns": len(t), "rewinds": self.cur["rewinds"],
              "rewind_at": self.cur["rewind_at"], "ctx_max": max([x[0] for x in tr] or [0]),
              "input_tokens": sum(x[0] for x in tr), "output_tokens": sum(x[1] for x in tr),
              "cache_read_tokens": sum(x[2] for x in tr), "usd": round(C.task_usd(tr, self.price), 6),
              "usd_no_cache": round(C.task_usd(tr, self.price, cache=False), 6), "seconds": seconds, "stop": stop, "at": now()}
        if extra: ev["extra"] = extra
        self._w(ev)
        self.cur = None
        return ev

    def from_legacy(self, r, scorer):
        """今の runner の 1 件の記録 (mcpmark の per_turn 形式: [[入力, 出力, 文脈の文字数], ...]) をそのまま取り込む。"""
        self.begin(r["task"])
        for pi, po, ch in r.get("per_turn", []):
            self.turn(pi, po, ctx_chars=ch)
        return self.end(r.get("ok"), scorer, seconds=r.get("seconds"), stop=r.get("stop", ""))


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]
