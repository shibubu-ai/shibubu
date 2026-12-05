#!/usr/bin/env python3
"""順 5 (S4): 推論を 2 コアに固定し、試験の道具を残りのコアで回したときの、トークンごとの揺れ。

llama-server を taskset で置き、/completion の流し出しで 1 トークンごとの到着の間隔を測る (受け手はコア 3)。
騒がしい隣 = 試験の道具 (more-itertools の unittest をくり返す) を 2 本。
条件:
  idle_pin   : 推論 コア0-1 固定 -t 2、隣なし
  iso        : 推論 コア0-1 固定 -t 2、隣 コア2-3 固定
  shared_t2  : 推論 固定なし -t 2、隣 固定なし
  shared_t4  : 推論 固定なし -t 4 (全コア)、隣 固定なし (何も考えない置き方)
  idle_t4    : 推論 固定なし -t 4、隣なし
"""
import argparse, json, os, signal, subprocess, sys, time, urllib.request, statistics

LLAMA = os.path.expanduser("~/w/llama.cpp/build/bin/llama-server")
TASK = os.path.expanduser("~/w/task/more-itertools-10.5.0")
NOISE = f"cd {TASK} && while true; do python3 -m unittest discover -s tests -q >/dev/null 2>&1; done"
CONDS = {
    "idle_pin": ("0,1", 2, None),
    "iso": ("0,1", 2, "2,3"),
    "shared_t2": (None, 2, "all"),
    "shared_t4": (None, 4, "all"),
    "idle_t4": (None, 4, None),
}


def stream(port, n, prompt):
    body = json.dumps({"prompt": prompt, "n_predict": n, "stream": True, "ignore_eos": True,
                       "temperature": 0, "cache_prompt": False}).encode()
    req = urllib.request.Request(f"http://127.0.0.1:{port}/completion", body, {"Content-Type": "application/json"})
    ts = []
    with urllib.request.urlopen(req, timeout=600) as r:
        for raw in r:
            if raw.startswith(b"data: "):
                ts.append(time.perf_counter())
    return [(b - a) * 1000 for a, b in zip(ts[1:], ts[2:])]  # 最初の字 (読み) を除く


def q(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p * len(xs)))]


def run(a):
    os.sched_setaffinity(0, {3})
    out = {}
    for name in a.conds.split(","):
        cores, th, noise = CONDS[name]
        cmd = [LLAMA, "-m", a.model, "-t", str(th), "-tb", str(th), "-c", "2048", "--port", str(a.port), "-np", "1", "--no-warmup"]
        if cores:
            cmd = ["taskset", "-c", cores] + cmd
        srv = subprocess.Popen(cmd, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(120):
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{a.port}/health", timeout=1); break
            except Exception:
                time.sleep(1)
        noise_p = []
        if noise:
            for i in range(2):
                c = NOISE if noise == "all" else f"taskset -c {noise} sh -c '{NOISE}'"
                noise_p.append(subprocess.Popen(["sh", "-c", c], preexec_fn=os.setsid))
        time.sleep(2)
        stream(a.port, 16, "Hello")  # 温める
        gaps = []
        for i in range(a.reps):
            gaps += stream(a.port, a.n, f"Write a long story about a robot number {i}.")
        for p in noise_p:
            os.killpg(p.pid, signal.SIGKILL)
        srv.send_signal(signal.SIGTERM); srv.wait()
        r = dict(n=len(gaps), mean=round(statistics.mean(gaps), 2), p50=round(q(gaps, .5), 2),
                 p99=round(q(gaps, .99), 2), p999=round(q(gaps, .999), 2), max=round(max(gaps), 2),
                 tok_s=round(1000 / statistics.mean(gaps), 2))
        out[name] = r
        print(name, json.dumps(r), flush=True)
    json.dump(out, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=os.path.expanduser("~/w/models/Qwen3-0.6B-Q8_0.gguf"))
    ap.add_argument("--conds", default="idle_pin,iso,shared_t2,shared_t4,idle_t4")
    ap.add_argument("--n", type=int, default=256); ap.add_argument("--reps", type=int, default=8)
    ap.add_argument("--port", type=int, default=8091); ap.add_argument("--out", default="jitter_0.6b.json")
    run(ap.parse_args())
