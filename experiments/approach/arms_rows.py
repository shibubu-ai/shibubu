"""腕ごと・用事ごとの合否を、共有の表に 1 行ずつ足す（spec 2 の決め、2026-12-01）。文面と返事は入れない。

各担当は自分の分だけ /mnt/project-files/agentos/results/arms/<担当名>.csv に足す（同じファイルに複数の箱から書かない）。
全部を合わせた表 /mnt/project-files/agentos/results/arms.csv は `--merge` で作り直す（approach が作る。誰が回してもよい）。

足す（AppWorld の data のある場所で。モデルは回さない。1 件数秒）:
  python <repo>/experiments/approach/arms_rows.py --exp <experiment 名> --arm <腕の名前> --model <モデル> \
      --owner <担当名> --split <train|dev> [--runs-jsonl <appworld_run.py の --out の行>] [--run <run の名前>]
  --runs-jsonl があれば、終わったか・申告したか・往復・新しく読んだ量はその行から取る。なければ AppWorld の採点と記録から取る。
  同じ (用事, 腕, run) の行が既にあれば足さない。
作り直す:
  python <repo>/experiments/approach/arms_rows.py --merge

列（COLS）:
  task_id, split, model, arm, finished(0/1), false_claim(0/1: complete_task を呼んだが終わっていない),
  gate_leftover, gate_answer_form, gate_repeat, gate_complete（1 = 門に当たった。門の決まりは select_by_gates.py の頭）,
  rounds, new_read_tokens, owner, run, added_at
"""
import argparse
import csv
import datetime
import glob
import json
import os

ROOT = "/mnt/project-files/agentos/results"
COLS = ["task_id", "split", "model", "arm", "finished", "false_claim", "gate_leftover", "gate_answer_form",
        "gate_repeat", "gate_complete", "rounds", "new_read_tokens", "owner", "run", "added_at"]


def merge():
    rows, seen = [], set()
    cols = list(COLS)  # 担当によって列がそろっていない (runner 64 は calls、seconds、commit を足している)。足りない欄は空で埋め、増えた欄は後ろに足す
    for f in sorted(glob.glob(os.path.join(ROOT, "arms", "*.csv"))):
        reader = csv.DictReader(open(f, newline=""))
        cols += [c for c in (reader.fieldnames or []) if c not in cols]
        for r in reader:
            k = (r["task_id"], r["arm"], r["run"], r["model"])
            if k in seen:
                continue
            seen.add(k)
            rows.append(r)
    with open(os.path.join(ROOT, "arms.csv"), "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols, restval="")
        w.writeheader()
        w.writerows(rows)
    print("arms.csv rows", len(rows))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--merge", action="store_true")
    ap.add_argument("--exp")
    ap.add_argument("--arm")
    ap.add_argument("--model")
    ap.add_argument("--owner")
    ap.add_argument("--split")
    ap.add_argument("--runs-jsonl", default="")
    ap.add_argument("--run", default="")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()
    if a.merge:
        return merge()
    from appworld.evaluator import evaluate_task
    from select_by_gates import gates, load_raw

    base = os.path.join("experiments", "outputs", a.exp, "tasks")
    ids = a.ids.split(",") if a.ids else sorted(os.listdir(base))
    runs = {}
    if a.runs_jsonl:
        for line in open(a.runs_jsonl):
            r = json.loads(line)
            runs[r["id"]] = r
    os.makedirs(os.path.join(ROOT, "arms"), exist_ok=True)
    out = os.path.join(ROOT, "arms", a.owner + ".csv")
    have = set()
    if os.path.exists(out):
        have = {(r["task_id"], r["arm"], r["run"]) for r in csv.DictReader(open(out, newline=""))}
    new = []
    run_name = a.run or a.exp
    for tid in ids:
        if (tid, a.arm, run_name) in have:
            continue
        raw = load_raw(os.path.join(base, tid, "logs", "api_calls.jsonl"))
        if raw is None:
            continue
        g = gates(tid, raw)
        r = runs.get(tid)
        if r is not None:
            fin = bool(r.get("finished"))
            cc = bool(r.get("called_complete"))
            rounds = r.get("steps", "")
            nr = (r.get("read_tokens") or 0) - (r.get("cached_tokens") or 0) if "read_tokens" in r else ""
        else:
            fin = bool(evaluate_task(tid, a.exp, save_report=False).success)
            cc = g["complete"]
            rounds, nr = "", ""
        new.append(dict(task_id=tid, split=a.split, model=a.model, arm=a.arm, finished=int(fin),
                        false_claim=int(cc and not fin), gate_leftover=int(not g["leftover"]),
                        gate_answer_form=int(not g["answer_form"]), gate_repeat=int(not g["repeat"]),
                        gate_complete=int(not g["complete"]), rounds=rounds, new_read_tokens=nr,
                        owner=a.owner, run=run_name,
                        added_at=datetime.datetime.utcnow().strftime("%Y-%m-%dT%H:%MZ")))
        print(tid, new[-1]["finished"], flush=True)
    write_header = not os.path.exists(out)
    with open(out, "a", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS)
        if write_header:
            w.writeheader()
        w.writerows(new)
    print("added", len(new), "->", out)


if __name__ == "__main__":
    main()
