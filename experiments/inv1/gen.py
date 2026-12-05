"""I1/I2: BFCL の全問 (dev と test、重なりは除く) を plain で解き、
貪欲 1 回 + 温度 0.7 の候補 K 回の、書いた呼び出し全文と正誤を保存する。
隠れ状態は feats.py が別に取る (同じモデルの transformers 版)。

python3 experiments/inv1/gen.py --model ~/w/models/Qwen3-0.6B-Q8_0.gguf --k 3 --out experiments/inv1/out/gen.jsonl
途中で止めても、続きから再開する (済んだ id と rep は飛ばす)。
"""
import argparse, json, os, sys, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import engine as E, tasks, bfcl

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True)
ap.add_argument("--k", type=int, default=3)
ap.add_argument("--temp", type=float, default=0.7)
ap.add_argument("--out", required=True)
ap.add_argument("--port", type=int, default=8191)
a = ap.parse_args()

done = set()
if os.path.exists(a.out):
    for l in open(a.out):
        r = json.loads(l); done.add((r["id"], r["rep"]))
leak = tasks.BFCL.leak()
qs = []
for sub in bfcl.SUBSETS:
    for q in bfcl.load(sub):
        if q["id"] in leak:
            continue
        qs.append((sub, q))
print("questions", len(qs), "leak excluded", len(leak), flush=True)
eng = E.Engine(a.model, port=a.port, ctx=8192, extra=["--cache-ram", "512"])  # 既定の 8GB の作り置きは機械のメモリを使い切るので絞る (出力は変わらない)
f = open(a.out, "a")
t0 = time.time()
try:
    for i, (sub, q) in enumerate(qs):
        for rep in range(a.k + 1):
            if (q["id"], rep) in done:
                continue
            if rep == 0:
                E.SAMPLING.update(temperature=0, seed=0)
            else:
                E.SAMPLING.update(temperature=a.temp, seed=rep)
            tools = bfcl.to_openai_tools(q["function"])
            r = eng.chat(q["question"][0], tools=tools)
            msg = r["choices"][0]["message"]
            calls = []
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                try:
                    args = json.loads(fn["arguments"]) if isinstance(fn["arguments"], str) else fn["arguments"]
                except ValueError:
                    args = fn["arguments"]
                calls.append({fn["name"]: args})
            ok, why = bfcl.score(q, calls)
            f.write(json.dumps({"id": q["id"], "sub": sub, "split": tasks.split_of(q["id"]), "rep": rep, "ok": ok, "why": why,
                                "calls": calls, "msg": msg, "gen_tok": r.get("usage", {}).get("completion_tokens")}, ensure_ascii=False) + "\n")
            f.flush()
        if i % 50 == 0:
            print(i, "%.0fs" % (time.time() - t0), flush=True)
finally:
    eng.stop()
