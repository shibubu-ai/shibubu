"""計測 12 の自前課題を回す。
  python3 run_synth.py MODEL --split dev --modes "text;pre=none;pre=none,sel=hkvd,r=0.15" [--kinds x2,x4,x6,h3] [--limit N] --out runs/NAME.jsonl
モードは ; で区切る。1 問ごとに、全部のモードを同じ問題で回す。"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from kv import KV

ap = argparse.ArgumentParser()
ap.add_argument("model")
ap.add_argument("--split", default="dev")
ap.add_argument("--modes", required=True)
ap.add_argument("--kinds", default="")
ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--out", required=True)
a = ap.parse_args()

rows = [json.loads(l) for l in open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "tasks.jsonl"))]
rows = [r for r in rows if r["split"] == a.split]
if a.kinds:
    ks = a.kinds.split(",")
    rows = [r for r in rows if r["id"].split("_")[0] in ks]
if a.limit:
    rows = rows[:a.limit]
modes = [m for m in a.modes.split(";") if m]
kv = KV(a.model)
os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
t0 = time.time()
done = set()
if os.path.exists(a.out):  # 途中で止めた回の続きから
    done = {(x["id"], x["mode"]) for x in map(json.loads, open(a.out))}
with open(a.out, "a") as f:
    for i, r in enumerate(rows):
        for m in modes:
            if (r["id"], m) in done:
                continue
            o = kv.ask(m, r["head"], r["docs"], r["tail"])
            o.update({"id": r["id"], "mode": m, "ok": r["answer"].lower() in o["answer"].lower(), "gold": r["answer"]})
            f.write(json.dumps(o, ensure_ascii=False) + "\n"); f.flush()
        kv.clear()
        if i % 10 == 9:
            print("%d/%d %.0fs" % (i + 1, len(rows), time.time() - t0), file=sys.stderr, flush=True)
kv.close()
