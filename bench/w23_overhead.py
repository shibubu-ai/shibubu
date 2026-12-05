"""W23 の前の計測: 往復を重ねる形 (W1 guided) の 1 往復の時間を「手間」と「計算」に分ける (BFCL dev)。

計算 = サーバーが数えたモデルの計算 (prompt_ms: 決まった文字と前の往復で選んだトークンを読む、predicted_ms: 選ぶ)。
手間 = 往復の壁時計 - 計算。HTTP、JSON、文字からトークンへの変換、キャッシュの照合、文法の組み立て、枠の準備を含む。
手間の中は、別に 3 つを測って目安を出す:
  http      ほぼ空の依頼 (/tokenize に 1 文字) の往復
  tokenize  その往復のプロンプト全体を /tokenize したときの時間 - http
  reread    前の往復で手元にあるはずのトークン数を超えて読み直したトークン数 (文字に戻して切り直したときのずれ)
比べる相手: plain (chat に tools を渡す 1 回の生成。llama.cpp は tools があると <tool_call> 以降を文法で縛る = 文法の縛りだけで 1 回の生成にした形)。
  python3 bench/w23_overhead.py --model Qwen3-0.6B-Q8_0.gguf --limit 8 --out bench/results/w23_overhead.json
1 往復ごとの行と、まとめを書く。まとめ: 1 問あたりの往復、壁時計、計算、手間 (内訳つき)、plain の 1 問の時間。
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import tasks
import variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--limit", type=int, default=8, help="分類ごとの問題数 (dev)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8191)
    a = ap.parse_args()
    B = tasks.BENCHES["bfcl"]
    eng = E.Engine(a.model, port=a.port, ctx=B.CTX)
    G, P = variants.load("guided"), variants.load("plain")
    trips, per_q = [], []
    try:
        g, p = G(eng), P(eng)
        orig = eng.complete
        state = {"last_n": None}

        def timed(prompt, n_predict=256, grammar=None, **kw):
            t0 = time.perf_counter()
            r = orig(prompt, n_predict=n_predict, grammar=grammar, **kw)
            wall = (time.perf_counter() - t0) * 1000
            tm = r["timings"]
            # 計測のための追加の呼び出し (壁時計には入れない。/tokenize は枠の KV に触らない)
            t1 = time.perf_counter(); eng.post("/tokenize", {"content": "a"}); http = (time.perf_counter() - t1) * 1000
            t2 = time.perf_counter(); n_tok = len(eng.tokenize(prompt)); tok = (time.perf_counter() - t2) * 1000
            expect = n_tok - state["last_n"] if (state["last_n"] is not None and kw.get("cache_prompt", True)) else n_tok
            trips.append(dict(wall_ms=wall, prompt_n=tm["prompt_n"], prompt_ms=tm["prompt_ms"], predicted_n=tm["predicted_n"],
                              predicted_ms=tm["predicted_ms"], http_ms=http, tokenize_ms=max(0.0, tok - http),
                              reread=max(0, tm["prompt_n"] - expect), grammar=bool(grammar), first=not kw.get("cache_prompt", True)))
            state["last_n"] = n_tok + tm["predicted_n"]
            return r

        eng.complete = timed
        for sub in B.SUBSETS:
            for q in B.load(sub, a.limit, "dev"):
                state["last_n"] = None
                k = len(trips)
                t0 = time.perf_counter(); g.bfcl(q); gw = (time.perf_counter() - t0) * 1000
                t0 = time.perf_counter(); p.bfcl(q); pw = (time.perf_counter() - t0) * 1000
                per_q.append(dict(id=q["id"], subset=sub, trips=len(trips) - k, guided_ms=gw, plain_ms=pw))
    finally:
        eng.stop()
    later = [t for t in trips if not t["first"]]  # 2 往復目から (1 往復目は前置き全体を読むので別)
    S = lambda xs, k: sum(x[k] for x in xs)
    n = len(later) or 1
    comp = S(later, "prompt_ms") + S(later, "predicted_ms")
    over = S(later, "wall_ms") - comp
    summary = dict(
        questions=len(per_q), trips_per_q=round(len(trips) / max(1, len(per_q)), 2),
        guided_ms_per_q=round(S(per_q, "guided_ms") / max(1, len(per_q)), 1), plain_ms_per_q=round(S(per_q, "plain_ms") / max(1, len(per_q)), 1),
        later_trips=len(later),
        per_trip_ms=dict(wall=round(S(later, "wall_ms") / n, 2), compute_read=round(S(later, "prompt_ms") / n, 2),
                         compute_choose=round(S(later, "predicted_ms") / n, 2), overhead=round(over / n, 2),
                         of_which_http=round(S(later, "http_ms") / n, 2), of_which_tokenize=round(S(later, "tokenize_ms") / n, 2)),
        overhead_share=round(over / max(1e-9, S(later, "wall_ms")), 3),
        read_tok_per_trip=round(S(later, "prompt_n") / n, 2), reread_tok_per_trip=round(S(later, "reread") / n, 2),
        choose_tok_per_trip=round(S(later, "predicted_n") / n, 2),
        model=os.path.basename(a.model), machine=os.uname().machine, threads=os.environ.get("BENCH_THREADS", str(os.cpu_count())))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": summary, "per_question": per_q, "trips": trips}, open(a.out, "w"), indent=1)
    print(json.dumps(summary, ensure_ascii=False, indent=1))


if __name__ == "__main__":
    main()
