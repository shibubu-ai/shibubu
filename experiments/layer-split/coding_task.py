"""道具が重い種類の仕事 (コードを書いて試験を回す) で、用事 1 件の時間を層に分ける。

SPEC 16 章の外れる条件: 「下の層は 1% 未満」は AppWorld の種類の仕事の値で、コードを書く仕事では
道具の実行が動いている時間の 36〜43% という公開値がある。同じ道具 (split.py) の考え方で、
道具の側の時間と、その中の OS の層 (システムコール、ページの失敗、入出力) を分けて出す。

用事: 公開のリポジトリ more-itertools 10.5.0 (MIT、PyPI の sdist、試験 663 件) に 1 か所の誤りを入れ、
モデルに道具 (試験を回す、grep、ファイルを読む、置き換える) で直させる。

eBPF が使えない箱でも動くように、OS の層は次の方法で数える:
  - 道具 (子プロセスの試験や grep): getrusage(RUSAGE_CHILDREN) の差分 → 利用者 CPU、カーネル CPU
    (システムコールなど、層 9)、ページの失敗 (小 / 大、層 7)、ブロック入出力の回数 (層 8)
  - エンジン (llama-server): /proc/<pid>/stat の utime / stime、/proc/<pid>/io の read_bytes / write_bytes
  - 自前のコード: 1 手の時間 − エンジンの時計 − 道具の時間
eBPF が使える機械では layers.bt を同時に付けると、エンジン側の内訳を細かくできる。

使い方:
  python3 coding_task.py --server ~/w/llama.cpp/build/bin/llama-server \
      --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --repo ~/w/task/more-itertools-10.5.0
結果は coding_results.jsonl に 1 行足す。
"""
import argparse, hashlib, json, os, re, resource, shutil, subprocess, sys, tempfile, time, urllib.request

BUG = ("more_itertools/more.py", "return sum(compress(repeat(1), zip(iterable)))",
       "return sum(compress(repeat(2), zip(iterable)))")

TOOLS = [
    {"type": "function", "function": {"name": "run_tests", "description": "Run the test suite with pytest. Returns the tail of the output.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string", "description": "test file or directory, default tests"}}}}},
    {"type": "function", "function": {"name": "grep", "description": "Search the repository for a regex. Returns matching lines as file:line:text.",
                                      "parameters": {"type": "object", "properties": {"pattern": {"type": "string"}}, "required": ["pattern"]}}},
    {"type": "function", "function": {"name": "read_file", "description": "Read lines start..end (1-based, inclusive) of a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "start": {"type": "integer"}, "end": {"type": "integer"}}, "required": ["path", "start", "end"]}}},
    {"type": "function", "function": {"name": "replace", "description": "Replace exactly one occurrence of old with new in a file.",
                                      "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}}, "required": ["path", "old", "new"]}}},
]

SYSTEM = ("You are a coding agent working in a Python repository. A test is failing. "
          "Use the tools to find the bug and fix it in the library code (not in the tests). "
          "When all tests pass, reply with a short summary and no tool call.")


def proc_stat(pid):
    try:
        f = open("/proc/%d/stat" % pid).read().rsplit(")", 1)[1].split()
        tick = os.sysconf("SC_CLK_TCK")
        cpu = {"utime_ms": int(f[11]) * 1000 / tick, "stime_ms": int(f[12]) * 1000 / tick,
               "minflt": int(f[7]), "majflt": int(f[9])}
    except OSError:
        return {}
    try:
        for line in open("/proc/%d/io" % pid):
            k, v = line.split(":")
            if k in ("read_bytes", "write_bytes", "syscr", "syscw"):
                cpu[k] = int(v)
    except OSError:
        pass
    return cpu


def diff(a, b):
    return {k: round(b[k] - a.get(k, 0), 2) for k in b}


class Tools:
    def __init__(self, repo, warm=None):
        self.repo = repo
        self.warm = warm
        self.warm_log = []

    def run(self, name, args):
        r0 = resource.getrusage(resource.RUSAGE_CHILDREN)
        t0 = time.perf_counter()
        try:
            out = getattr(self, "t_" + name)(**args)
        except Exception as e:  # 道具の誤りはそのままモデルに返す
            out = "error: %s" % e
        wall = (time.perf_counter() - t0) * 1000
        r1 = resource.getrusage(resource.RUSAGE_CHILDREN)
        os_side = {"user_ms": round((r1.ru_utime - r0.ru_utime) * 1000, 1), "sys_ms": round((r1.ru_stime - r0.ru_stime) * 1000, 1),
                   "minflt": r1.ru_minflt - r0.ru_minflt, "majflt": r1.ru_majflt - r0.ru_majflt,
                   "inblock": r1.ru_inblock - r0.ru_inblock, "oublock": r1.ru_oublock - r0.ru_oublock}
        return out, wall, os_side

    def path(self, path):
        """モデルが絶対パスで書いても、作業用の写しの中を指すようにする (元のリポジトリを書き換えない)。"""
        path = str(path)
        for marker in ("more_itertools/", "tests/"):
            if marker in path and os.path.isabs(path):
                path = path[path.index(marker):]
        full = os.path.realpath(os.path.join(self.repo, path))
        if not full.startswith(os.path.realpath(self.repo) + os.sep):
            raise ValueError("path outside the repository: %s" % path)
        return full

    def sh(self, cmd):
        p = subprocess.run(cmd, cwd=self.repo, capture_output=True, text=True, timeout=600)
        return p.stdout + p.stderr

    def t_run_tests(self, path="tests"):
        path = os.path.relpath(self.path(path), self.repo)
        out = self.sh([sys.executable, "-m", "pytest", "-q", "-x", "--no-header", "-p", "no:cacheprovider", path])
        if self.warm is not None:  # O9 の負ける条件: 温めた回し方と結果が食い違うか
            from warm_tests import compare
            self.warm_log.append(compare(self.repo, self.warm, path))
        return out[-2500:]

    def t_grep(self, pattern):
        out = self.sh(["grep", "-rnE", pattern, "more_itertools", "tests"])
        return "\n".join(out.splitlines()[:40]) or "(no match)"

    def t_read_file(self, path, start, end):
        lines = open(self.path(path)).read().splitlines()
        start, end = max(1, int(start)), min(len(lines), int(end), int(start) + 80)
        return "\n".join("%d: %s" % (i, lines[i - 1]) for i in range(start, end + 1))

    def t_replace(self, path, old, new):
        p = self.path(path)
        s = open(p).read()
        if s.count(old) != 1:
            return "error: old text found %d times" % s.count(old)
        open(p, "w").write(s.replace(old, new))
        return "ok"


def chat(port, messages, cache_dir=None, cache_tag="", start=None):
    """モデルを 1 回呼ぶ。cache_dir があれば、同じ依頼 (会話、道具、書ける上限、札) の返事は記録から返す (SPEC P19)。

    温度 0、同時 1 のときだけ使う。同じ用事を、温めた道具と立ち上げ直す道具で比べるときに、モデルを回し直さずに済む。
    記録から返した回は replayed=True を付け、エンジンの時計は記録したときの値をそのまま使う。
    記録には用事の中身が入るので、cache_dir はリポジトリの外に置く。start はエンジンを遅れて起こす関数 (全部記録から返せば起こさない)。
    """
    body = {"messages": messages, "tools": TOOLS, "temperature": 0, "seed": 100, "max_tokens": 512}
    path = None
    if cache_dir:
        key = hashlib.sha256(json.dumps([cache_tag, body], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = os.path.join(cache_dir, key + ".json")
        if os.path.exists(path):
            out = json.load(open(path, encoding="utf-8"))["out"]
            out["replayed"] = True
            return out
    if start:
        start()
    req = urllib.request.Request("http://127.0.0.1:%d/v1/chat/completions" % port, json.dumps(body).encode(), {"Content-Type": "application/json"})
    out = json.load(urllib.request.urlopen(req, timeout=1800))
    if path:
        os.makedirs(cache_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"tag": cache_tag, "out": out}, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--server", required=True)
    ap.add_argument("--model", required=True)
    ap.add_argument("--repo", required=True, help="展開した more-itertools-10.5.0")
    ap.add_argument("--port", type=int, default=8193)
    ap.add_argument("--max-steps", type=int, default=16)
    ap.add_argument("--threads", type=int, default=os.cpu_count())
    ap.add_argument("--note", default="")
    ap.add_argument("--cache-dir", help="返事の記録の置き場 (リポジトリの外)。温度 0、同時 1 のときだけ")
    ap.add_argument("--compare-warm", action="store_true", help="試験のたびに cold / fork / inproc の 3 通りで回して結果を突き合わせる (時間は道具の時間に入る)")
    a = ap.parse_args()

    work = tempfile.mkdtemp(prefix="coding-task-")
    repo = os.path.join(work, "repo")
    shutil.copytree(os.path.expanduser(a.repo), repo)
    path, old, new = BUG
    p = os.path.join(repo, path)
    s = open(p).read()
    assert s.count(old) == 1
    open(p, "w").write(s.replace(old, new))

    srv = None

    def start():
        nonlocal srv
        if srv is not None:
            return
        srv = subprocess.Popen([os.path.expanduser(a.server), "-m", os.path.expanduser(a.model), "--port", str(a.port), "-c", "32768",
                                "-t", str(a.threads), "--jinja", "--reasoning", "off", "--parallel", "1"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        for _ in range(600):
            try:
                urllib.request.urlopen("http://127.0.0.1:%d/health" % a.port, timeout=2)
                return
            except Exception:
                time.sleep(1)

    cache_tag = "%s|%s" % (os.path.basename(a.model), BUG[2])
    if not a.cache_dir:
        start()
    try:
        warm = None
        if a.compare_warm:
            from warm_tests import WarmPair
            warm = WarmPair(repo)
        tools = Tools(repo, warm)
        messages = [{"role": "system", "content": SYSTEM},
                    {"role": "user", "content": "The test suite of this repository (more-itertools) fails. Find and fix the bug."}]
        steps = []
        t_task = time.perf_counter()
        for i in range(a.max_steps):
            w0 = time.perf_counter()
            e0 = proc_stat(srv.pid) if srv else {}
            r = chat(a.port, messages, a.cache_dir, cache_tag, start)
            e1 = proc_stat(srv.pid) if srv and not r.get("replayed") else e0
            tm = r.get("timings", {})
            msg = r["choices"][0]["message"]
            calls = msg.get("tool_calls") or []
            step = {"prefill_ms": round(tm.get("prompt_ms", 0), 1), "prefill_tok": tm.get("prompt_n", 0),
                    "decode_ms": round(tm.get("predicted_ms", 0), 1), "gen_tok": tm.get("predicted_n", 0),
                    "engine_os": diff(e0, e1), "replayed": bool(r.get("replayed")), "tools": []}
            messages.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls} if calls else
                            {"role": "assistant", "content": msg.get("content") or ""})
            for c in calls:
                name = c["function"]["name"]
                try:
                    args = json.loads(c["function"]["arguments"] or "{}")
                except json.JSONDecodeError:
                    args = {}
                out, wall, os_side = tools.run(name, args)
                step["tools"].append({"name": name, "args": args, "wall_ms": round(wall, 1), "os": os_side, "out_chars": len(out)})
                messages.append({"role": "tool", "tool_call_id": c.get("id", ""), "content": out})
            step["wall_ms"] = round((time.perf_counter() - w0) * 1000, 1)
            steps.append(step)
            print("step %d: %s  wall %.0fms (prefill %.0f, decode %.0f, tools %.0f)" % (
                i, ",".join(t["name"] for t in step["tools"]) or "answer", step["wall_ms"], step["prefill_ms"], step["decode_ms"],
                sum(t["wall_ms"] for t in step["tools"])), flush=True)
            if not calls:
                # 終わったと言ったら、試験で確かめる (終わりの確かめ、SPEC 14 章 H6)。落ちていれば結果を返して続けさせる
                out, wall, os_side = tools.run("run_tests", {})
                step["tools"].append({"name": "check", "args": {}, "wall_ms": round(wall, 1), "os": os_side, "out_chars": len(out)})
                if re.search(r"\d+ passed", out) and "failed" not in out:
                    break
                messages.append({"role": "user", "content": "The tests still fail. Fix the code with the replace tool.\n" + out})
        task_ms = (time.perf_counter() - t_task) * 1000
        # 記録から返した往復は、その時のエンジンの時計を足して、モデルを回した場合の用事の時間に揃える
        task_ms += sum(st["prefill_ms"] + st["decode_ms"] for st in steps if st.get("replayed"))
        final, _, _ = Tools(repo).run("run_tests", {})
        solved = bool(re.search(r"\d+ passed", final)) and "failed" not in final and "error" not in final.lower()
    finally:
        if a.compare_warm and warm is not None:
            warm.close()
        if srv is not None:
            srv.terminate()
            srv.wait()

    pre = sum(s["prefill_ms"] for s in steps)
    dec = sum(s["decode_ms"] for s in steps)
    tool = sum(t["wall_ms"] for s in steps for t in s["tools"])
    tool_sys = sum(t["os"]["sys_ms"] for s in steps for t in s["tools"])
    tool_user = sum(t["os"]["user_ms"] for s in steps for t in s["tools"])
    eng_sys = sum(s["engine_os"].get("stime_ms", 0) for s in steps)
    own = task_ms - pre - dec - tool
    rows = [
        ("4 言語とランタイム (自前のコードと通信)", own, True),
        ("5 モデルの計算: 読む", pre, True),
        ("5 モデルの計算: 書く", dec, True),
        ("道具の実行 (試験、grep、読み書き)", tool, True),
        ("  道具の中: 利用者の CPU", tool_user, False),
        ("  道具の中: カーネルの CPU (層 9 のシステムコールなど)", tool_sys, False),
        ("  エンジンの中: カーネルの CPU (層 9)", eng_sys, False),
    ]
    print("\n用事 1 件: %.1f s、%d 手 (うち記録から %d 手)、解けた: %s" % (task_ms / 1000, len(steps), sum(1 for st in steps if st.get("replayed")), solved))
    for n, v, add in rows:
        print("%-52s %10.0fms %7.2f%%%s" % (n, v, 100 * v / task_ms, "" if add else " (内側)"))
    flt = sum(t["os"]["minflt"] for s in steps for t in s["tools"])
    mflt = sum(t["os"]["majflt"] for s in steps for t in s["tools"])
    inb = sum(t["os"]["inblock"] for s in steps for t in s["tools"])
    eio = sum(s["engine_os"].get("read_bytes", 0) + s["engine_os"].get("write_bytes", 0) for s in steps)
    print("道具のページの失敗 (層 7): 小 %d 回、大 %d 回 / 道具のブロック読み込み (層 8): %d 回 / エンジンの入出力: %d バイト" % (flt, mflt, inb, eio))
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": a.note, "model": os.path.basename(a.model), "threads": a.threads,
           "task": "more-itertools-10.5.0 ilen bug", "solved": solved, "task_ms": round(task_ms, 1), "steps": steps,
           "rows": [{"layer": n, "ms": round(v, 1), "additive": add} for n, v, add in rows],
           "warm_compare": tools.warm_log,
           "tool_minflt": flt, "tool_majflt": mflt, "tool_inblock": inb, "engine_io_bytes": eio}
    if tools.warm_log:
        print("温めた回し方との一致 (O9): fork %d/%d、inproc %d/%d" % (
            sum(w["fork_agrees"] for w in tools.warm_log), len(tools.warm_log),
            sum(w["inproc_agrees"] for w in tools.warm_log), len(tools.warm_log)))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "coding_results.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    shutil.rmtree(work, ignore_errors=True)


if __name__ == "__main__":
    main()
