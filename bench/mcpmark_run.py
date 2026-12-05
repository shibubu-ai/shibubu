"""MCP-3 の下見: MCPMark (eval-sys/mcpmark) の Filesystem の易しい課題を、本物の MCP サーバー越しに回す。

  python3 bench/mcpmark_run.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --mcpmark ~/w/mcpmark --env ~/w/mcpm_env \
      --tasks file_context/file_splitting,file_context/pattern_matching --arms plain,guided

MCPMark と同じにしているもの:
  - 道具: 公式の @modelcontextprotocol/server-filesystem@2025.12.18 (stdio)。対象のフォルダは課題ごとに最初の状態を写したもの
  - 指示: MCPMark の system 文と、description.md + 「Note: ...」の文 (src/base/task_manager.py と同じ)
  - 判定: 課題の verify.py (FILESYSTEM_TEST_DIR を渡す)。判定役のモデルは使わない
違うところ (CPU で回すため): 往復の上限 30 (MCPMark は 100)、1 往復に書くのは 1,024 トークンまで、思考なし、温度 0。
腕:
  plain  : 今のふつうの形。/v1/chat/completions に道具の説明を全部渡し、モデルが JSON で呼ぶ
  guided : W1。同じプロンプトで、呼ぶかどうかはモデルの最初のトークン、道具の名前と値だけをモデルに書かせ、括弧や鍵はランタイムが書く
推論は CPU 0,1 の 2 コアに固定し、MCP サーバーと判定は 2,3 に置く (SPEC 0.6 の決まり 7)。
1 件ごとに結果を追記するので、落ちても続きから回せる (--skip-done)。
"""
import argparse, datetime, json, os, shutil, subprocess, sys, tempfile, time
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "variants"))
import engine as E

SYSTEM = ("You are a helpful agent that uses tools iteratively to complete the user's task, "
          'and when finished, provides the final answer or simply states "Task completed" without further tool calls.')
NOTE = "\n\nNote: Based on your understanding, solve the task all at once by yourself, don't ask for my opinions on anything."
FS_SERVER = os.environ.get("MCPM_FS_SERVER", os.path.expanduser("~/w/fsmcp/node_modules/.bin/mcp-server-filesystem"))


def _taskset(cores, cmd):
    return (["taskset", "-c", cores] + cmd) if shutil.which("taskset") else cmd


PG_SERVER = os.path.expanduser("~/w/pgmcp/bin/postgres-mcp")
PG_ENV = {"POSTGRES_HOST": "localhost", "POSTGRES_PORT": "5432", "POSTGRES_USERNAME": "postgres", "POSTGRES_PASSWORD": "password"}


class MCP:
    def __init__(self, root, server="filesystem", db=None):
        self.root = root
        if server == "postgres":
            cmd, env = [PG_SERVER, "--access-mode=unrestricted"], dict(os.environ, DATABASE_URI="postgresql://postgres:password@localhost:5432/" + db)
        else:
            cmd, env = [FS_SERVER, root], None
        self.p = subprocess.Popen(_taskset(os.environ.get("MCPM_TOOL_CORES", "2,3"), cmd), stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, text=True, env=env)
        self.n = 0
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "murasaki-bench", "version": "0"}})
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"); self.p.stdin.flush()

    def rpc(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}) + "\n")
        self.p.stdin.flush()
        while True:
            m = json.loads(self.p.stdout.readline())
            if m.get("id") == self.n:
                return m

    def tools(self):
        return self.rpc("tools/list", {})["result"]["tools"]

    def call(self, name, args):
        return self.call_checked(name, args)[0]

    def call_checked(self, name, args):
        """(結果の文, 失敗か)。サーバーは失敗を isError で返し、文は "Error" で始まらないことがある (Access denied 等)。"""
        m = self.rpc("tools/call", {"name": name, "arguments": args})
        if "error" in m:
            return "Error: " + json.dumps(m["error"]), True
        r = m["result"]
        return "\n".join(c.get("text", "") for c in r.get("content", []) if c.get("type") == "text"), bool(r.get("isError"))

    def close(self):
        self.p.kill()


def openai_tools(ts):
    return [{"type": "function", "function": {"name": t["name"], "description": t.get("description", ""),
                                              "parameters": t.get("inputSchema", {"type": "object", "properties": {}})}} for t in ts]


class _ViewV3MCPWrapper:
    """Wrap MCP client calls with runtime/view_v3 HandleStore and handle lookup tools."""

    def __init__(self, inner):
        self._inner = inner
        try:
            from runtime import view_v3
        except ImportError:
            import sys as _sys
            _sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runtime"))
            import view_v3
        self._view_v3 = view_v3
        self.store = view_v3.HandleStore()
        self.raw_chars = 0
        self.shown_chars = 0

    def tools(self):
        return self._inner.tools()

    def extra_tools(self):
        return [
            {
                "name": "murasaki_show",
                "description": "Show a paged preview of a stored handle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "handle": {"type": "string"},
                        "offset": {"type": "integer"},
                        "limit": {"type": "integer"},
                    },
                    "required": ["handle"],
                },
            },
            {
                "name": "murasaki_get",
                "description": "Search or read specific lines/keys from a stored handle.",
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "handle": {"type": "string"},
                        "pattern": {"type": "string"},
                        "start_line": {"type": "integer"},
                        "end_line": {"type": "integer"},
                    },
                    "required": ["handle"],
                },
            },
            {
                "name": "murasaki_handles",
                "description": "List stored handles and their sizes.",
                "inputSchema": {"type": "object", "properties": {}},
            },
        ]

    def call(self, name, args):
        if name == "murasaki_show":
            try:
                txt, _ = self.store.show(args.get("handle", ""))
                return txt
            except KeyError as e:
                return f"Error: {e}"
        if name == "murasaki_get":
            try:
                txt, _ = self.store.get(
                    args.get("handle", ""),
                    start=args.get("start"),
                    end=args.get("end"),
                    key=args.get("key"),
                )
                return txt
            except (KeyError, TypeError) as e:
                return f"Error: {e}"
        if name == "murasaki_handles":
            return json.dumps(self.store.list_handles(), ensure_ascii=False)
        raw = self._inner.call(name, args)
        self.raw_chars += len(raw)
        res = self.store.format_or_store(raw)
        self.shown_chars += len(res["text"])
        return res["text"]

    def close(self):
        return self._inner.close()


def apply_e14_v3_mods(query, ts, mcp, mods, max_ratio=0.40):
    """Apply E14 tool pre-selection (+e14) and/or view_v3 handle store (+v3) to MCP tools."""
    selected_ts = list(ts)
    e14_info = None
    if "e14" in mods and selected_ts:
        try:
            from runtime import tool_selector
        except ImportError:
            import sys as _sys
            _sys.path.insert(0, os.path.join(os.path.dirname(HERE), "runtime"))
            import tool_selector
        specs = [tool_selector.ToolSpec(name=t["name"], description=t.get("description", "")) for t in selected_ts]
        sel = tool_selector.SimilaritySelector().select(query, specs, max_ratio=max_ratio)
        keep = set(sel.selected)
        selected_ts = [t for t in selected_ts if t["name"] in keep]
        e14_info = {"total": len(ts), "selected": len(selected_ts), "names": sel.selected}

    if "v3" in mods:
        mcp = _ViewV3MCPWrapper(mcp)
        selected_ts = selected_ts + mcp.extra_tools()
    return selected_ts, mcp, e14_info
MAX_TOKENS = int(os.environ.get("MCPM_MAX_TOKENS", "4096"))
CTX = 32768


def step_plain(eng, msgs, tools, acc):
    r = eng.chat(msgs, tools=tools, max_tokens=MAX_TOKENS)
    u, tm = r.get("usage", {}), r.get("timings", {})
    acc["prompt_tok"] += u.get("prompt_tokens", 0); acc["gen_tok"] += u.get("completion_tokens", 0)
    # 往復ごとの記録: 送った入力トークン、書いた出力トークン、送った文脈の文字数 (費用の見積もり用)
    acc.setdefault("per_turn", []).append([u.get("prompt_tokens", 0), u.get("completion_tokens", 0), sum(len(str(m.get("content") or "")) for m in msgs)])
    if os.environ.get("MCPM_TURNLOG"):  # 往復ごとの記録をその場で追記 (上限で止められても残る)
        with open(os.environ["MCPM_TURNLOG"], "a") as f:
            f.write(json.dumps({"task": os.environ.get("MCPM_TASK"), "arm": os.environ.get("MCPM_ARM"), "turn": len(acc["per_turn"]), "prompt_tok": u.get("prompt_tokens", 0), "gen_tok": u.get("completion_tokens", 0),
                                "ctx_chars": acc["per_turn"][-1][2], "t": round(time.time(), 1)}) + "\n")
    acc["prompt_ms"] += tm.get("prompt_ms", 0); acc["gen_ms"] += tm.get("predicted_ms", 0)
    choice = r["choices"][0]
    m = choice["message"]
    calls = []
    for tc in m.get("tool_calls") or []:
        a = tc["function"]["arguments"]
        try:
            a = json.loads(a) if isinstance(a, str) else a
        except ValueError:
            a = {}
        calls.append((tc["function"]["name"], a))
    truncated = (choice.get("finish_reason") == "length") and not calls
    return m.get("content") or "", calls, truncated


def step_guided(g, eng, msgs, tools, fns, acc):
    """W1。前置きの文はモデルが自由に書く (MCPMark の課題では、呼ぶ前に説明を書くのがふつう)。
    モデルが呼び出しの始まり (<tool_call>) を書いた時点で止め、そこから先は guided と同じく、名前と値だけをモデルに書かせる。"""
    p = eng.apply_template(msgs, tools=tools)
    F = g.fmt
    a2 = {"prompt_tok": 0, "gen_tok": 0, "prompt_ms": 0.0, "gen_ms": 0.0, "turns": 0}
    opener = F.open.split("\n")[0]
    r = eng.complete(p, n_predict=MAX_TOKENS, stop=[opener, "<|im_end|>"])
    t = r["timings"]
    a2["prompt_tok"] += t["prompt_n"]; a2["gen_tok"] += t["predicted_n"]; a2["prompt_ms"] += t["prompt_ms"]; a2["gen_ms"] += t["predicted_ms"]
    text = r["content"]
    calls = []
    if r.get("stopping_word") == opener:
        p2 = p + text
        out = F.open
        a2["gen_tok"] += 1  # 止めた <tool_call> の 1 トークン
        while len(calls) < 8:
            out, name, args = g._one(p2, out, fns, tools, a2)
            calls.append((name, args))
            if F.join is None:
                break
            nxt = g._go(p2 + out, None, 2, a2)
            if not nxt.strip() or not F.join.lstrip().startswith(nxt.strip()):
                break
            out += F.join
    for k in ("prompt_tok", "gen_tok", "prompt_ms", "gen_ms"):
        acc[k] += a2[k]
    truncated = bool(r.get("stopped_limit")) and not calls
    return text.strip(), calls, truncated


def pg_admin(sql_text):
    subprocess.run(["psql", "-h", "localhost", "-U", "postgres", "-d", "postgres", "-qc", sql_text], capture_output=True, check=True,
                   env=dict(os.environ, PGPASSWORD="password"))


def run_task(eng, arm, mcpmark, envroot, task, max_turns, server="filesystem", difficulty="easy"):
    os.environ["MCPM_TASK"], os.environ["MCPM_ARM"] = task, arm
    tdir = os.path.join(mcpmark, "tasks", server, difficulty, task)
    meta = json.load(open(os.path.join(tdir, "meta.json")))
    work = tempfile.mkdtemp(prefix="mcpm_")
    db = None
    if server == "postgres":
        tpl = task.split("/")[0]
        db = "t_%s_%s" % (task.replace("/", "_"), os.getpid())
        pg_admin('DROP DATABASE IF EXISTS "%s"' % db)
        pg_admin('CREATE DATABASE "%s" WITH TEMPLATE "%s"' % (db, tpl))
        root = work
    else:
        state = meta["meta_data"]["stateUrl"].rsplit("/", 1)[1].replace(".zip", "")
        root = os.path.join(work, state)
        shutil.copytree(os.path.join(envroot, state), root)
    mcp = MCP(root, server, db)
    ts = mcp.tools()
    desc_text = open(os.path.join(tdir, "description.md")).read()
    base, *mods = arm.split("+")  # 例: plain+h20b+h24 / plain+e14+v3
    ts, mcp, e14_info = apply_e14_v3_mods(desc_text, ts, mcp, mods)
    tools = openai_tools(ts)
    fns = [{"name": t["name"], "description": t.get("description", ""), "parameters": t.get("inputSchema", {})} for t in ts]
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": desc_text + NOTE}]
    acc = {"prompt_tok": 0, "gen_tok": 0, "prompt_ms": 0.0, "gen_ms": 0.0, "tool_ms": 0.0, "calls": 0, "bad_calls": 0,
           "repeat_cut": 0, "gate_back": 0, "same_calls": 0, "truncated_turns": 0, "aid_turns": 0}
    t0 = time.time(); turns = 0; stop = "max_turns"
    readonly = {t["name"] for t in ts if (t.get("annotations") or {}).get("readOnlyHint") is True}
    seen, writes, gated, trunc_retries = {}, 0, False, 0
    g = None
    if "mv0" in mods:  # mcp_murasaki_v0 (凍結): 紙めくり・書き込み前の確かめ・同じ失敗の繰り返し止め (bench/mcp_murasaki.py)
        import mcp_murasaki
        mcp = mcp_murasaki.Murasaki(mcp, readonly)
        tools = tools + mcp_murasaki.more_tool()
    elif "mv1" in mods:  # mcp_murasaki_v1: 新規作成の確認スキップ + SQL確認オフ（既存ファイル上書き・edit_fileのみ確認）
        import mcp_murasaki
        mcp = mcp_murasaki.Murasaki(mcp, readonly, skip_new_write=True, confirm_sql=False)
        tools = tools + mcp_murasaki.more_tool()
    elif "n6" in mods:  # N6 (SPEC 13.15): murasaki_do で 1 往復に何回も呼ぶ (bench/mcp_do.py)。確かめ・切り詰め・more なし
        import mcp_do
        mcp = mcp_do.Do(mcp)
        tools = mcp_do.do_tool() + tools
        msgs[0]["content"] += ("\n\nBatching: When you need 2 or more tool calls whose arguments are already known "
                               "(e.g. listing folders, reading multiple files, or creating/writing files), "
                               "batch them in one `murasaki_do` call instead of calling tools one by one. "
                               "Example: `murasaki_do(steps=[{\"tool\": \"list_directory\", \"args\": {\"path\": \".\"}}, "
                               "{\"tool\": \"read_text_file\", \"args\": {\"path\": \"a.txt\"}}])`.")
    elif "py" in mods or "mpy" in mods:  # N6-Python (py=CodeAct対照 / mpy=murasaki強み入り: N11 AST検査+G18原子的巻き戻し+OS1読込キャッシュ)
        import mcp_py
        is_mpy = "mpy" in mods
        mcp = mcp_py.Py(mcp, ts, ast_guard=is_mpy, atomic=is_mpy, cache_reads=is_mpy)
        tools = mcp_py.py_tool(ts) + tools
        msgs[0]["content"] += ("\n\nPython batching: Prefer calling `run_python(code=...)` whenever you can combine "
                               "2 or more steps (loops, reading multiple files, filtering, or multiple writes). "
                               "Available Python functions:\n" + mcp_py.format_signatures(ts))
    # mv2 (SPEC 13.16 削ぎ落とし): 確認なし・60% 未満は切らない・more なし = 包みを付けない。差は記録 (aid_turns・ctx_fill_max) だけ
    aid_prev, aid_next = 0, False  # mv0/mv1: 補助の文 (確認・めくり・止め) を返した次の往復を補助の往復として数える
    if base.startswith("guided"):
        import variants
        g = variants.load(base)(eng)
    try:
        while turns < max_turns:
            turns += 1
            if hasattr(mcp, "compact") and "nocompact" not in mods:
                mcp.compact(msgs)
            text, calls, truncated = step_plain(eng, msgs, tools, acc) if base == "plain" else step_guided(g, eng, msgs, tools, fns, acc)
            if acc.get("per_turn") and aid_next:
                acc["aid_turns"] += 1
            aid_next = False
            if not calls:
                msgs.append({"role": "assistant", "content": text})
                if truncated:
                    acc["truncated_turns"] += 1
                    if trunc_retries < 2:
                        trunc_retries += 1
                        msgs.append({"role": "user", "content": "Note from the system: your previous response hit the token limit before calling a tool. Continue concisely and invoke the required tool call now."})
                        continue
                    stop = "truncated"
                    break
                stop = "answered"
                if "h24" in mods and writes == 0 and not gated:
                    # H24: 終わりの申し出の時点で、状態を変える呼び出しが 1 回もなければ 1 回だけ差し戻す
                    gated = True; acc["gate_back"] += 1
                    msgs.append({"role": "user", "content": "Note from the system: no file has been created or changed yet in this task. If the task asks for an output file or a change, do it now; otherwise reply again with your final answer."})
                    continue
                break
            trunc_retries = 0
            rep = all(seen.get(n + " " + json.dumps(a, sort_keys=True, ensure_ascii=False), [0])[0] >= 1 for n, a in calls)
            if acc.get("per_turn"):
                acc["per_turn"][-1].append(int(rep))  # 4 つ目: この往復の呼び出しが全部、前にも同じ引数で呼んだものなら 1 (同じ呼び出しの繰り返し)
            if os.environ.get("MCPM_TURNLOG") and rep:
                with open(os.environ["MCPM_TURNLOG"], "a") as f:
                    f.write(json.dumps({"task": task, "arm": arm, "turn": turns, "repeat": 1}) + "\n")
            tcs = [{"id": "c%d_%d" % (turns, i), "type": "function", "function": {"name": n, "arguments": json.dumps(a, ensure_ascii=False)}}
                   for i, (n, a) in enumerate(calls)]
            msgs.append({"role": "assistant", "content": text, "tool_calls": tcs})
            for tc, (n, a) in zip(tcs, calls):
                ts0 = time.time()
                key = n + " " + json.dumps(a, sort_keys=True, ensure_ascii=False)
                seen.setdefault(key, [0, None])
                seen[key][0] += 1
                acc["same_calls"] += seen[key][0] > 1
                if "h20b" in mods and seen[key][0] >= 3:
                    # H20b: 同じ道具に同じ引数の 3 回目以降は実行せず、1 回目の結果を「もう済んでいる」の一言つきで返す (読み出しも同じ)
                    acc["repeat_cut"] += 1
                    res = ("Note from the system: this exact call (same tool, same arguments) was already made %d times; it was not run again. "
                           "Result of the first call:\n" % (seen[key][0] - 1)) + (seen[key][1] or "")
                else:
                    res = mcp.call(n, a)
                    if seen[key][1] is None:
                        seen[key][1] = res
                    if n not in readonly and not res.startswith("Error"):
                        writes += 1
                acc["tool_ms"] += (time.time() - ts0) * 1000; acc["calls"] += 1
                acc["bad_calls"] += res.startswith("Error")
                msgs.append({"role": "tool", "tool_call_id": tc["id"], "content": res if n == "murasaki_do" else res[:20000]})  # murasaki_do は段ごとに 20000 で切ってある
            st = getattr(mcp, "stat", None) or {}
            aid_now = st.get("checked", 0) + st.get("more", 0) + st.get("err_stop", 0)
            aid_next, aid_prev = aid_now > aid_prev, aid_now
    except Exception as ex:
        stop = "error: " + repr(ex)[:200]
    finally:
        mcp.close()
    sec = time.time() - t0
    mstat = getattr(mcp, "stat", None)
    if mstat and "do_steps" in mstat:  # n6: 呼び出しの数 = モデルが書いた呼び出し (calls) と、道具が実際に走った数 (tool_steps)
        acc.update(mstat, tool_steps=acc["calls"] - mstat["do_calls"] + mstat["do_steps"])
    acc["ctx_fill_max"] = round(max([t[0] for t in acc.get("per_turn", [])] or [0]) / CTX, 3)
    v = subprocess.run(_taskset(os.environ.get("MCPM_TOOL_CORES", "2,3"), [sys.executable, os.path.join(tdir, "verify.py")]), capture_output=True, text=True,
                       env=dict(os.environ, FILESYSTEM_TEST_DIR=root, POSTGRES_DATABASE=db or "", **PG_ENV), timeout=300)
    shutil.rmtree(work, ignore_errors=True)
    if db:
        pg_admin('DROP DATABASE IF EXISTS "%s" WITH (FORCE)' % db)
    if os.environ.get("MCPM_TRACE"):  # 呼び出しの記録と判定の全文を残す (課題の文面は MCPMark の公開データ)
        with open(os.environ["MCPM_TRACE"], "a") as f:
            f.write(json.dumps({"task": task, "arm": arm, "messages": msgs[2:], "verify": v.stdout[-4000:]}, ensure_ascii=False) + "\n")
    return dict(acc, **({"mv0": mstat} if mstat else {}), task=task, arm=arm, server=server, difficulty=difficulty, ok=v.returncode == 0, turns=turns, stop=stop, seconds=round(sec, 1),
                verify_tail=v.stdout.strip().splitlines()[-1:] if v.stdout.strip() else v.stderr.strip()[-200:])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--mcpmark", default=os.path.expanduser("~/w/mcpmark"))
    ap.add_argument("--env", default=os.path.expanduser("~/w/mcpm_env"))
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--arms", default="plain,guided")
    ap.add_argument("--server", default="filesystem", choices=["filesystem", "postgres"])
    ap.add_argument("--difficulty", default="easy", choices=["easy", "standard"])
    ap.add_argument("--max-turns", type=int, default=30)
    ap.add_argument("--out", default=os.path.join(HERE, "results", "mcpmark", "runs.jsonl"))
    ap.add_argument("--note", default="")
    ap.add_argument("--meter", default="", help="計測器の run 名 (bench/results/meter/<名前>__<腕>.jsonl に往復ごとの記録を足す。bench/meter/README.md)")
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    os.environ.setdefault("BENCH_THREADS", "2")
    eng = E.Engine(a.model, port=int(os.environ.get("MCPM_PORT", "8290")), ctx=CTX)
    if shutil.which("taskset"):
        subprocess.run(["taskset", "-acp", os.environ.get("MCPM_INFER_CORES", "0,1"), str(eng.proc.pid)], capture_output=True)
    meters = {}
    done = set()
    if os.path.exists(a.out):
        for l in open(a.out):
            r = json.loads(l)
            if r.get("note") == a.note and r.get("difficulty", "easy") == a.difficulty and r.get("server", "filesystem") == a.server:
                done.add((r["task"], r["arm"]))
    try:
        for task in a.tasks.split(","):
            for arm in a.arms.split(","):
                if (task, arm) in done:
                    continue
                r = run_task(eng, arm, a.mcpmark, a.env, task, a.max_turns, a.server, a.difficulty)
                r.update(model=os.path.basename(a.model), note=a.note, threads=os.environ["BENCH_THREADS"],
                         at=datetime.datetime.now(datetime.timezone.utc).isoformat(timespec="seconds"))
                with open(a.out, "a") as f:
                    f.write(json.dumps(r, ensure_ascii=False) + "\n")
                if a.meter:  # 採点は MCPMark 公式の verify の結果 (r["ok"]) をそのまま使う
                    from meter.meter import Meter, engine_info
                    if arm not in meters:
                        meters[arm] = Meter("%s__%s" % (a.meter, arm.replace("+", "_")), "MCPMark (%s)" % a.server, r["model"], arm, split="",
                                            engine=engine_info(binary=os.environ.get("LLAMA_SERVER", "llama-server"), threads=r["threads"], ctx=32768,
                                                               tool_format="OpenAI tools (llama.cpp chat template)"), note=a.note)
                    meters[arm].from_legacy(r, "MCPMark verify (%s/%s)" % (a.server, a.difficulty))
                print(json.dumps({k: r[k] for k in ("task", "arm", "ok", "turns", "stop", "seconds", "calls", "bad_calls", "gen_tok", "prompt_tok")}, ensure_ascii=False), flush=True)
    finally:
        eng.stop()


if __name__ == "__main__":
    main()
