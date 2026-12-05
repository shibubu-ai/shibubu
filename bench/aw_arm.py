"""AppWorld の腕を 1 つだけ、続きから回せる形で回す (長い計測が途中で止められても、終わった用事は残る)。

計測台 (run.py) と同じエンジン・同じ試作・同じ appworld_run.py を使い、--resume で用事ごとに追記する。
  python3 bench/aw_arm.py --model M.gguf --variant pager --out bench/results/aw/pager.jsonl --every 3 --limit 6
集計は appworld_run.py --summarize --out <同じファイル>。
"""
import argparse, os, subprocess, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import tasks
import variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--variant", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="dev")
    ap.add_argument("--every", type=int, default=1)
    ap.add_argument("--limit", type=int, default=6)
    ap.add_argument("--port", type=int, default=8190)
    ap.add_argument("--ids", nargs="*", help="用事の id を直に指定 (速い用事で当たりを付けるとき、SPEC P19)")
    ap.add_argument("--cache-dir", help="会話と返事の記録の置き場 (リポジトリの外)。札はモデルと試作名で分ける")
    ap.add_argument("--short-prompt", action="store_true", help="公式の指示文なしの短い指示で回すことを、わざと選ぶ")
    ap.add_argument("--temperature", type=float, default=0, help="pass@N 用。0 が既定")
    ap.add_argument("--seed", type=int, default=100)
    ap.add_argument("--steps-out", help="往復ごとの記録 (数字だけ)。回し直しで会話が分かれた往復を見るとき")
    ap.add_argument("--experiment", help="AppWorld の experiment 名。既定は arm_<腕>。種ごとに分けるときに付ける")
    a = ap.parse_args()
    prompt = os.environ.get("BENCH_APPWORLD_PROMPT")
    if not a.short_prompt and not (prompt and os.path.exists(prompt)):
        # 指示文なしだと短い指示で回り、モデルが print なしの式を書いて出力が空のまま上限まで回る (2026-12-01、止まらないの担当)
        sys.exit("BENCH_APPWORLD_PROMPT が無いか、ファイルが見つかりません (%r)。公式の ReAct の指示文 "
                 "(appworld-repo/experiments/prompts/react_code_agent/instructions.txt) を指してください。"
                 "短い指示でわざと回すときは --short-prompt。" % prompt)
    B = tasks.BENCHES["appworld"]
    V = variants.load(a.variant)
    eng = E.Engine(a.model, port=a.port, ctx=B.CTX, extra=list(getattr(V, "engine_args", [])) + list(getattr(B, "ENGINE_EXTRA", [])))
    try:
        v = V(eng)
        wd = os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld"))
        tool = os.environ.get("BENCH_APPWORLD_TOOL") or os.path.join(HERE, "..", "experiments", "person-yardstick", "appworld_run.py")  # inv10 の対数確率の包みに替えるとき
        os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
        cmd = [os.environ.get("BENCH_APPWORLD_PYTHON", os.path.join(wd, "venv", "bin", "python3")), tool,
               "--base-url", v.appworld_base_url(), "--split", a.split, "--every", str(a.every), "--limit", str(a.limit),
               "--out", os.path.abspath(a.out), "--resume", "--experiment", a.experiment or "arm_%s" % a.variant,
               "--temperature", str(a.temperature), "--seed", str(a.seed)]
        cmd += list(getattr(V, "appworld_extra_args", []))
        if a.ids:
            cmd += ["--ids"] + a.ids
        if a.steps_out:
            cmd += ["--steps-out", os.path.abspath(a.steps_out)]
        if a.cache_dir:
            # 札に試作名を入れる: 腕は会話を代理の中で書き換えるので、基準の返事を腕に使い回してはいけない
            cmd += ["--cache-dir", a.cache_dir, "--cache-tag", "%s|%s" % (os.path.basename(a.model), a.variant)]
        if os.environ.get("BENCH_APPWORLD_PROMPT"):
            cmd += ["--prompt-file", os.environ["BENCH_APPWORLD_PROMPT"]]
        subprocess.run(cmd, cwd=wd, check=False)
    finally:
        eng.stop()


if __name__ == "__main__":
    main()
