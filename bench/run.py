"""共通の計測台。全試作を同じ公開ベンチマーク・同じモデル・同じ採点で測り、bench/results/ に積む。

  python3 bench/run.py --model ~/w/models/Qwen3-0.6B-Q8_0.gguf --bench bfcl --variants plain,short --limit 40
  python3 bench/report.py      # docs/benchmarks.md を作り直す

比較は常に「同じモデル・同じ機械で plain (普通の使い方) を回した値」との差で出す。
plain を同じ回で必ず一緒に回す (--variants に plain がなければ足す)。
"""
import argparse, datetime, json, os, platform, subprocess, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import variants
import tasks

RES = os.path.join(HERE, "results")


def machine():
    try:
        g = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True, timeout=10).stdout.strip()
    except Exception:
        g = ""
    ngl = "-ngl" in os.environ.get("BENCH_ENGINE_ARGS", "")
    if g and ngl:
        return "gpu:" + g.split("\n")[0]
    cpu = platform.processor() or platform.machine()
    try:
        cpu = [l.split(":", 1)[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0]
    except Exception:
        pass
    return "cpu:%s x%s" % (cpu, os.environ.get("BENCH_THREADS", os.cpu_count()))


def engine_info(model):
    """エンジンの版と設定を記録する (同じモデルでもエンジンと設定で点が動くため。The Silent Hyperparameter)。"""
    import hashlib
    srv = os.environ.get("BENCH_LLAMA_SERVER", E.DEFAULT_SERVER)
    src = os.path.dirname(os.path.dirname(os.path.dirname(srv)))  # .../llama.cpp/build/bin/llama-server → .../llama.cpp
    try:
        ver = subprocess.run(["git", "-C", src, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        ver = ""
    h = hashlib.sha256()
    with open(model, "rb") as f:  # 先頭 64MB と大きさで同じファイルかを見分ける (全体のハッシュは大きいモデルで遅い)
        h.update(f.read(64 << 20))
    return {"engine": "llama.cpp", "engine_ver": ver, "engine_env_args": os.environ.get("BENCH_ENGINE_ARGS", ""),
            "model_bytes": os.path.getsize(model), "model_sha_head64m": h.hexdigest()[:16],
            "sampling": "temperature 0, seed 0, 思考なし (enable_thinking=false)", "threads": os.environ.get("BENCH_THREADS", str(os.cpu_count()))}


def git_sha():
    try:
        return subprocess.run(["git", "-C", HERE, "rev-parse", "--short", "HEAD"], capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--bench", default="bfcl", choices=list(tasks.BENCHES))
    ap.add_argument("--variants", default="plain")
    ap.add_argument("--subsets", default=None, help="カンマ区切り。既定はその課題の全部")
    ap.add_argument("--limit", type=int, default=None, help="分類ごとの問題数 (等間隔に選ぶ)")
    ap.add_argument("--split", default="test", choices=["dev", "test", "all"],
                    help="dev = 調整用 (形式や文法を直すときはこちらだけ見る)、test = 表に載せる評価用")
    ap.add_argument("--repeat", type=int, default=1, help="同じ問題を k 回解く (種を 0..k-1 に変える)。pass^k と pass@k を出す")
    ap.add_argument("--temperature", type=float, default=0.0, help="--repeat と一緒に使う。0 だと k 回とも同じになる")
    ap.add_argument("--resume", default=None, help="落ちた回の id。同じ場所に続きから書く (AppWorld は用事ごとに追記して続きから回す)")
    ap.add_argument("--note", default="")
    ap.add_argument("--port", type=int, default=8190)
    a = ap.parse_args()

    vs = [v.strip() for v in a.variants.split(",") if v.strip()]
    if "plain" not in vs and not os.environ.get("BENCH_PLAIN_ELSEWHERE"):
        # BENCH_PLAIN_ELSEWHERE=<run id>: 同じ設定の plain を別の回で同時に回しているときだけ (2 本を並べて回す箱)。meta に残す
        vs.insert(0, "plain")
    B = tasks.BENCHES[a.bench]
    subsets = a.subsets.split(",") if a.subsets else B.SUBSETS
    run_id = a.resume or datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%d-%H%M%S")
    os.makedirs(os.path.join(RES, "runs", run_id), exist_ok=True)
    meta = {"run_id": run_id, "bench": a.bench, "model": os.path.basename(a.model), "machine": machine(),
            "git": git_sha(), "tool_delay_ms": float(os.environ.get("BENCH_TOOL_DELAY_MS", 0) or 0), "note": a.note, "plain_elsewhere": os.environ.get("BENCH_PLAIN_ELSEWHERE"), "limit": a.limit, "split": a.split, "repeat": a.repeat, "temperature": a.temperature}
    meta.update(engine_info(a.model))
    meta["ctx"] = B.CTX  # P17: 文脈の幅
    print(json.dumps(meta, ensure_ascii=False))

    eng, eng_args = None, None
    try:
        for vname in vs:
            V = variants.load(vname)
            if getattr(V, "engine_args", []) is None:  # 必要なもの (小さいモデルなど) がない試作は飛ばす
                print("skip %s: %s" % (vname, getattr(V, "about", "")))
                continue
            want = list(getattr(V, "engine_args", []))
            want_env = dict(getattr(V, "engine_env", {}) or {})
            # 腕ごとに台を立て直す。同じ台のままだと、前の腕と同じ依頼文の読み込みがエンジンの記録 (--cache-ram) から返り、
            # 後の腕の時間が短く出る (2026-12-01 に mcp の腕で読む時間が 558ms → 41ms になって見つけた)。BENCH_REUSE_ENGINE=1 で前の動き
            if eng is None or (want, want_env) != eng_args or os.environ.get("BENCH_REUSE_ENGINE") != "1":
                if eng:
                    eng.stop()
                eng, eng_args = E.Engine(a.model, port=a.port, ctx=B.CTX, extra=want + list(getattr(B, "ENGINE_EXTRA", [])), env=want_env), (want, want_env)
            v = V(eng)
            try:  # chat テンプレートも記録する (テンプレートの違いで点が動くため)
                import hashlib
                tmpl = eng.post("/props", {}) if False else json.loads(__import__("urllib.request").request.urlopen(eng.url + "/props").read())
                meta["chat_template_sha"] = hashlib.sha256(tmpl.get("chat_template", "").encode()).hexdigest()[:16]
                # P9: エンジンの既定の設定を書き出す (既定の違いだけで点が大きく動くため。繰り返しの罰、文頭の印、標本の取り方、枠の出どころ)
                g = (tmpl.get("default_generation_settings") or {}).get("params", {})
                keys = ("repeat_penalty", "repeat_last_n", "presence_penalty", "frequency_penalty", "dry_multiplier",
                        "top_k", "top_p", "min_p", "typ_p", "xtc_probability", "top_n_sigma", "samplers")
                eargs = want + list(getattr(B, "ENGINE_EXTRA", [])) + os.environ.get("BENCH_ENGINE_ARGS", "").split()
                meta["engine_defaults"] = {k: g[k] for k in keys if k in g}
                meta["chat_template_source"] = "--chat-template の指定" if any(x.startswith("--chat-template") for x in eargs) else "GGUF の中"
                meta["bos_token"] = tmpl.get("bos_token")
                try:  # 実際に送る最初の依頼のトークン列の先頭 (文頭の印が二重になっていないか)
                    ptxt = eng.apply_template([{"role": "user", "content": "hi"}])
                    ids = eng.post("/tokenize", {"content": ptxt, "add_special": True, "with_pieces": True})["tokens"]
                    pieces = [t["piece"] if isinstance(t, dict) else t for t in ids[:8]]
                    meta["first_tokens_head"] = pieces
                    bos = tmpl.get("bos_token") or ""
                    meta["bos_count_head"] = sum(1 for t in pieces if bos and t == bos)
                except Exception as ex:
                    meta["first_tokens_head"] = "取れず: %s" % ex
            except Exception:
                pass
            meta["engine_args"] = " ".join(want + list(getattr(B, "ENGINE_EXTRA", [])))
            done = set()
            if a.resume and os.path.exists(os.path.join(RES, "summary.jsonl")):
                done = {(r["variant"], r["subset"]) for r in map(json.loads, open(os.path.join(RES, "summary.jsonl"))) if r["run_id"] == run_id}
            for sub in subsets:
                if (vname, sub) in done:
                    continue
                det_path = os.path.join(RES, "runs", run_id, "%s-%s.jsonl" % (vname, sub))
                det = open(det_path, "w")
                rows = []
                if getattr(B, "RUNNER", False):  # 課題側が丸ごと回す種目 (AppWorld)
                    rows = B.run_all(v, sub, a.limit, a.split, det_path, run_id)
                    for row in rows:
                        det.write(json.dumps(row, ensure_ascii=False) + "\n")
                qs = [] if getattr(B, "RUNNER", False) else B.load(sub, a.limit, a.split)
                for q, rep in [(q, k) for q in qs for k in range(a.repeat)]:
                    E.SAMPLING.update(temperature=a.temperature, seed=rep)
                    t = time.time()
                    try:
                        out = getattr(v, B.METHOD)(B.prepare(q))
                    except Exception as ex:  # 試作が落ちた問題は不正解として数える
                        out = {"error": repr(ex)[:300], "ms": (time.time() - t) * 1000}
                    ok, why, extra = B.score(q, out)
                    row = {"id": q["id"], "rep": rep, "ok": ok, "why": why, **extra,
                           **{k: out.get(k) for k in tasks.COLS + ("fwd", "draft_n", "draft_accepted", "ttft_ms", "prep_ms", "tok_s", "feat_tok", "feat_ms", "raw", "error")}}
                    row.setdefault("turns", 1); row["turns"] = row["turns"] or 1
                    row["tool_ms"] = row.get("tool_ms") or 0
                    if row.get("fwd") is None and isinstance(row.get("gen_tok"), (int, float)):
                        # モデルの前向き計算の回数: 読む 1 回 (往復ごと) + 書く 1 トークンごとに 1 回 - 先読みで当たった分
                        row["fwd"] = row["turns"] + row["gen_tok"] - (out.get("draft_accepted") or 0)
                    rows.append(row)
                    det.write(json.dumps(row, ensure_ascii=False) + "\n"); det.flush()
                det.close()
                summ = dict(meta, variant=vname, about=getattr(V, "about", ""), layer=getattr(V, "layer", ""),
                            stage=getattr(V, "stage", ""), subset=sub,
                            **tasks.common(rows), **tasks.pass_k(rows), **B.summarize(rows))
                with open(os.path.join(RES, "summary.jsonl"), "a") as f:
                    f.write(json.dumps(summ, ensure_ascii=False) + "\n")
                print("%-10s %-18s %s" % (vname, sub, B.fmt(summ)), flush=True)
    finally:
        if eng:
            eng.stop()


if __name__ == "__main__":
    main()
