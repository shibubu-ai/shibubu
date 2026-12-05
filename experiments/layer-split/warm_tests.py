"""試験の立ち上げを温めた場合と、毎回立ち上げ直した場合で、結果が食い違わないかを数える (SPEC の O9 の負ける条件)。

3 通りの回し方:
  cold     毎回 `python -m pytest` を新しいプロセスで起こす (今のやり方)
  fork     pytest を読み込んだ常駐プロセスが、試験のたびに fork し、子で pytest.main を回す。
           ライブラリはまだ読み込んでいないので、子は毎回ファイルから読み直す
  inproc   常駐プロセスの中で pytest.main をくり返す。ライブラリは前の回のものが残る
           (書き換えが反映されない危険がある。比べる相手として置く)

使い方 (単体): python3 warm_tests.py --repo ~/w/task/more-itertools-10.5.0
  誤りを入れる → 3 通りで回す → 直す → 3 通りで回す、を行い、合否と時間を並べる。
coding_task.py からは --compare-warm で、モデルが試験を回すたびに 3 通りで回して突き合わせる。
"""
import argparse, io, json, os, re, shutil, subprocess, sys, tempfile, time
from contextlib import redirect_stdout, redirect_stderr

ARGS = ["-q", "-x", "--no-header", "-p", "no:cacheprovider"]


def summarize(out):
    m = re.findall(r"(\d+) (passed|failed|error|errors)", out)
    d = {k.rstrip("s"): int(n) for n, k in m}
    return {"passed": d.get("passed", 0), "failed": d.get("failed", 0) + d.get("error", 0), "ok": "failed" not in out and bool(d.get("passed"))}


def run_cold(repo, path="tests"):
    t = time.perf_counter()
    p = subprocess.run([sys.executable, "-m", "pytest", *ARGS, path], cwd=repo, capture_output=True, text=True, timeout=600)
    return p.stdout + p.stderr, (time.perf_counter() - t) * 1000


class Warm:
    """pytest を読み込んだ常駐プロセス。fork と inproc の両方を受け持つ。"""

    CHILD = r'''
import io, json, os, sys, time
from contextlib import redirect_stdout, redirect_stderr
import pytest
os.chdir(sys.argv[1]); sys.path.insert(0, sys.argv[1])
ARGS = json.loads(sys.argv[2])
def go(path):
    buf = io.StringIO()
    with redirect_stdout(buf), redirect_stderr(buf):
        pytest.main(ARGS + [path])
    return buf.getvalue()
for line in sys.stdin:
    mode, path = json.loads(line)
    t = time.perf_counter()
    if mode == "fork":
        r, w = os.pipe()
        pid = os.fork()
        if pid == 0:
            os.close(r); out = go(path).encode(); os.write(w, out); os._exit(0)
        os.close(w); chunks = []
        while True:
            b = os.read(r, 65536)
            if not b: break
            chunks.append(b)
        os.close(r); os.waitpid(pid, 0); out = b"".join(chunks).decode()
    else:
        out = go(path)
    print(json.dumps({"out": out[-2500:], "ms": (time.perf_counter() - t) * 1000}), flush=True)
'''

    def __init__(self, repo):
        self.p = subprocess.Popen([sys.executable, "-c", self.CHILD, repo, json.dumps(ARGS)], stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, text=True)

    def run(self, mode, path="tests"):
        self.p.stdin.write(json.dumps([mode, path]) + "\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        return r["out"], r["ms"]

    def close(self):
        self.p.stdin.close()
        self.p.wait()


class WarmPair:
    """fork と inproc は別々の常駐プロセスにする。同じプロセスで inproc を回すと、親にライブラリが読み込まれ、
    その後の fork の子が古いライブラリを引き継いで結果が食い違った (2026-11-30 に確かめた)。"""

    def __init__(self, repo):
        self.w = {"fork": Warm(repo), "inproc": Warm(repo)}

    def run(self, mode, path="tests"):
        return self.w[mode].run(mode, path)

    def close(self):
        for w in self.w.values():
            w.close()


def compare(repo, warm, path="tests"):
    res = {}
    for mode in ("cold", "fork", "inproc"):
        out, ms = run_cold(repo, path) if mode == "cold" else warm.run(mode, path)
        res[mode] = dict(summarize(out), ms=round(ms, 1))
    res["fork_agrees"] = res["fork"]["ok"] == res["cold"]["ok"] and res["fork"]["failed"] == res["cold"]["failed"]
    res["inproc_agrees"] = res["inproc"]["ok"] == res["cold"]["ok"] and res["inproc"]["failed"] == res["cold"]["failed"]
    return res


def main():
    from coding_task import BUG
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", required=True)
    a = ap.parse_args()
    work = tempfile.mkdtemp(prefix="warm-")
    repo = os.path.join(work, "repo")
    shutil.copytree(os.path.expanduser(a.repo), repo)
    path, old, new = BUG
    f = os.path.join(repo, path)
    src = open(f).read()
    warm = WarmPair(repo)
    rows = []
    try:
        for label, text in (("誤りあり", src.replace(old, new)), ("直した後", src), ("また誤り", src.replace(old, new))):
            open(f, "w").write(text)
            r = compare(repo, warm)
            rows.append((label, r))
            print("%-8s cold %s %5.0fms | fork %s %5.0fms 一致 %s | inproc %s %5.0fms 一致 %s" % (
                label, r["cold"]["ok"], r["cold"]["ms"], r["fork"]["ok"], r["fork"]["ms"], r["fork_agrees"],
                r["inproc"]["ok"], r["inproc"]["ms"], r["inproc_agrees"]))
    finally:
        warm.close()
        shutil.rmtree(work, ignore_errors=True)
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "warm_results.jsonl"), "a") as fh:
        fh.write(json.dumps({"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "rows": rows}, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
