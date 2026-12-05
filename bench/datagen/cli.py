"""python3 bench/datagen/cli.py <splits|pick|solve|export|check>  (リポジトリの直下から。solve は AppWorld の入った python で)

  splits : AppWorld の分割の id 一覧を appworld_splits.json に書く (id だけ)
  pick   : 学習に使える課題を n 個表示 (混入検査を通ったものだけ)
  solve  : 課題を K 回ずつ解かせて生の記録を追記 (--resume で終わった (課題, 試行) は飛ばす)
  export : 生の記録から SFT 用の JSONL (--format messages|steps)
  check  : 課題 id と分割名を直に渡して混入検査を試す
生の記録には課題の文面が入る (AppWorld の決まり: 平文をリポジトリに置かない)。出力先は既定で ~/w/datagen (BENCH_DATAGEN_DIR)。
"""
import argparse, json, os, sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datagen import convert, holes, leak, solve  # noqa: E402

OUT = os.environ.get("BENCH_DATAGEN_DIR", os.path.expanduser("~/w/datagen"))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    sp.add_parser("splits")
    p = sp.add_parser("pick"); p.add_argument("-n", type=int, default=10); p.add_argument("--start", type=int, default=0)
    p = sp.add_parser("check"); p.add_argument("ids", nargs="+"); p.add_argument("--split", default="train")
    p = sp.add_parser("solve")
    p.add_argument("--base-url", default=""); p.add_argument("--model", default="local")
    p.add_argument("-n", type=int, default=10); p.add_argument("--start", type=int, default=0); p.add_argument("--ids", nargs="*")
    p.add_argument("-k", type=int, default=1, help="1 課題あたりの試行数"); p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=100); p.add_argument("--max-steps", type=int, default=50); p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--prompt-file"); p.add_argument("--out", default=os.path.join(OUT, "raw.jsonl")); p.add_argument("--lenient-holes", action="store_true")
    p.add_argument("--oracle", choices=["replay", "repeat"], help="検査用: モデルの代わりにお手本の解を答える (学習には使えない印が付く)")
    p.add_argument("--meter", help="bench/meter の run 名 (記録を meter 形式でも残す。出力先は OUT/meter)")
    p = sp.add_parser("export")
    p.add_argument("raw", nargs="+"); p.add_argument("--out", required=True); p.add_argument("--format", default="messages", choices=sorted(convert.FORMATS))
    p.add_argument("--keep-error-steps", action="store_true"); p.add_argument("--allow-test-only", action="store_true"); p.add_argument("--prompt-file")
    a = ap.parse_args()

    if a.cmd == "splits":
        from appworld import load_task_ids
        d = {s: list(load_task_ids(s)) for s in ("train", "dev", "test_normal", "test_challenge")}
        json.dump(d, open(leak.SPLITS_JSON, "w"), indent=0)
        print({k: len(v) for k, v in d.items()}); return
    gate = leak.load_gate()
    if a.cmd == "pick":
        print(" ".join(leak.pick_tasks(gate, a.n, a.start))); return
    if a.cmd == "check":
        ok, bad = gate.filter(a.ids, a.split)
        print("通る:", ok); [print("落ちる:", i, r) for i, r in bad.items()]; sys.exit(1 if bad else 0)
    if a.cmd == "export":
        sha = None
        if a.prompt_file:
            import hashlib; sha = hashlib.sha256(open(a.prompt_file, encoding="utf-8").read().encode()).hexdigest()[:12]
        man = convert.export(a.raw, a.out, gate, a.format, current_prompt_sha=sha, mask_error_steps=not a.keep_error_steps, allow_test_only=a.allow_test_only)
        print({k: v for k, v in man.items() if k != "dropped_detail"}); return
    # solve
    from datagen.appworld_env import AppWorldEnv
    env = AppWorldEnv(a.prompt_file)
    ids = a.ids or leak.pick_tasks(gate, a.n, a.start)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    done = set()
    if os.path.exists(a.out):
        done = {(r["task_id"], r["attempt"]) for r in convert.read_raw([a.out])}
    meter = None
    if a.meter:
        from meter.meter import Meter
        meter = Meter(a.meter, "AppWorld", a.model, "datagen", split="train", out_dir=os.path.join(OUT, "meter"), owner="datagen",
                      note="学習データ生成の試し。records には取り込まない")
    chat = solve.http_chat(a.base_url, a.model, a.temperature, a.seed, a.max_tokens)
    src = {"model": a.model, "temperature": a.temperature, "seed": a.seed, "max_steps": a.max_steps}
    for tid in ids:
        for k in range(a.k):
            if (tid, k) in done: continue
            seed_k = a.seed + k
            chat = solve.http_chat(a.base_url, a.model, a.temperature, seed_k, a.max_tokens)
            source = {**src, "seed": seed_k}
            if a.oracle:
                from datagen import oracle
                chat, source = oracle.make_chat(tid, a.oracle), {"model": "oracle-" + a.oracle, "test_only": True}
            rec = solve.solve_task(env, tid, chat, "train", k, a.max_steps, source=source, prompt_sha=env.prompt_sha,
                                   gate=gate, lenient_holes=a.lenient_holes, meter=meter)
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            print(tid, k, "公式:", rec["official"]["success"], "穴:", rec["hole"]["ok"], rec["hole"]["reasons"], "歩:", len(rec["steps"]), rec["stop"], flush=True)


if __name__ == "__main__":
    main()
