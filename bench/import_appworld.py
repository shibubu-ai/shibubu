"""ほかのスレッドが appworld_run.py で回した AppWorld の記録を、比較表 (summary.jsonl) に 1 回分として取り込む。
  python3 bench/import_appworld.py --run-id spec-aw-4b-dev --model Qwen3.5-4B-Q4_K_M.gguf --note "..." \\
      plain=/mnt/project-files/agentos/appworld/runs/q35_4b_react_dev.jsonl goalcheck=.../q35_4b_goalcheck_dev.jsonl
最初の腕を plain (同じ回の基準) として扱う。束全体の時間は記録にないので、何も動いていない時間の列は空になる。"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tasks

ap = argparse.ArgumentParser()
ap.add_argument("--run-id", required=True); ap.add_argument("--model", required=True)
ap.add_argument("--machine", default="cpu (spec スレッドの箱) x4"); ap.add_argument("--engine-ver", default="")
ap.add_argument("--note", default=""); ap.add_argument("--split", default="dev")
ap.add_argument("arms", nargs="+")
a = ap.parse_args()
os.makedirs(os.path.join(HERE, "results", "runs", a.run_id), exist_ok=True)
for arm in a.arms:
    name, path = arm.split("=", 1)
    rows = []
    for l in open(path):
        r = json.loads(l)
        rows.append({"id": r["id"], "ok": r["finished"], "why": r.get("stop", ""), "turns": r["steps"], "prompt_tok": r["read_tokens"],
                     "cached_tok": r["cached_tokens"], "gen_tok": r["written_tokens"], "prompt_ms": r["read_ms"], "gen_ms": r["write_ms"],
                     "tool_ms": r["exec_ms"], "ms": r["seconds"] * 1000, "api_calls": r["api_calls"], "called_complete": r["called_complete"],
                     "queue_wall_ms": 0, "queue_busy_ms": 0})
    with open(os.path.join(HERE, "results", "runs", a.run_id, "%s-appworld.jsonl" % name), "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    s = dict(run_id=a.run_id, bench="appworld", model=a.model, machine=a.machine, git="", note=a.note, limit=len(rows), split=a.split,
             engine="llama.cpp", engine_ver=a.engine_ver, ctx=32768, variant=name, about="取り込み: " + os.path.basename(path),
             layer="なし (基準)" if name == "plain" else "", stage="基準" if name == "plain" else "", subset="appworld",
             **tasks.common(rows), **tasks.AppWorldBench.summarize(rows))
    with open(os.path.join(HERE, "results", "summary.jsonl"), "a") as f:
        f.write(json.dumps(s, ensure_ascii=False) + "\n")
    print(name, tasks.AppWorldBench.fmt(s))
