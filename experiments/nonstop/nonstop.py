"""止まらない試作 (SPEC 14 章の A1、A2、A5、A7)。AppWorld の用事を続けて渡し、人の合図なしでどこまで進むかを測る。

OS の役 (この試作の「監督」) が持つもの:
  - 目的: 渡された用事の一覧と、それぞれの終わりの条件 (complete_task が呼ばれた、または往復の予算を使い切った)
  - 仕事の一覧と状態: queued / running / waiting (道具待ち) / done、往復の数、途中の状態の写し
  - 記録: events.jsonl (時刻つきの出来事。用事の文面や解は入れない)

腕 (--parts で選ぶ。空なら「今のやり方」):
  base  今のチャット型エージェントの止まり方を模す。
        - モデルがコードを書かずに文だけ返したら、人の「続けて」を待つ (人の合図 R)
        - 用事が 1 つ終わったら、人が次の用事を渡すのを待つ (人の合図 G)
        - 落ちたら、人が気づいて最初からやり直させる (人の合図 K)
        人を待つ時間は実際には待たず、記録に「人待ち」として書く (長さは report で、今日の記録の実測から入れる)。
  A1    目的が次の一歩を持つ。文だけの返事には、OS が目的と終わりの条件を言い直して次の一歩を起こす。
        用事が終わったら、OS が一覧の次を起こす。人の合図は最初の 1 回だけ。
  A2    待ちは仕事の状態。用事を --concurrency 件まで同時に持ち、道具を待つ仕事だけが止まり、モデルは別の仕事を進める。
        仕事ごとに llama-server の席 (slot) を分け、KV は席ごとに残る。
  A5    落ちても続く。往復ごとに、世界の状態 (AppWorld の DB の差分)、Python の変数、会話を OS が写す。
        落ちたら、OS がすぐ写しから戻して続きをさせる。
  A7    空いた時間を下調べに回す。モデルが何もしていない間に、まだ始めていない用事の段取りをモデルに書かせ、
        その用事を始めるときに「前に書いた段取り (違っているかもしれない)」として渡す。API は呼ばない。

決まり (APPWORLD.md と SPEC 0.1):
  - API の呼び出しを道具の側に書き込まない。OS が足すのは文だけ (目的の言い直し、段取り、落ちたことの知らせ)。
    戻すときも、モデルのコードを流し直さず、保存した DB の状態と変数を戻す。
  - 調整は train と dev だけ。記録に用事の文面も解も入れない。

使い方は README.md。
"""
import argparse
import hashlib
import json
import os
import pickle
import shutil
import signal
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request

REAL_SLEEP = time.sleep  # AppWorld は world.execute の間 time.sleep を差し替えるので、本物を先に持っておく
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "person-yardstick"))
sys.path.insert(0, HERE)

LOCAL_APPS = {"api_docs", "supervisor"}  # 手元扱いで待たない (implementer 5 の overlap_run.py と同じ)


def clock():
    return os.times().elapsed  # AppWorld は中で時計を止めるので time は使わない。プロセスをまたいで同じ基準


class Journal:
    def __init__(self, path):
        self.path = path
        self.lock = threading.Lock()

    def write(self, **ev):
        ev["t"] = round(clock(), 3)
        with self.lock, open(self.path, "a") as f:
            f.write(json.dumps(ev) + "\n")


def task_hash(tid, salt):
    return int(hashlib.sha256((salt + tid).encode()).hexdigest(), 16)


# ------------------------------------------------------------------ 文 (OS が足すのは文だけ)

def a1_nudge(instruction):
    return ("[OS] This task is not finished yet: complete_task has not been called, so no one has received a result. "
            "You are working autonomously and nobody will reply to text. The goal is still:\n"
            + instruction + "\n"
            "Done means: the apps' state satisfies the goal, and apis.supervisor.complete_task(...) has been called "
            "(with answer=... if the task asks for information). "
            "Reply now with the next ```python code block that moves the task forward. "
            "If you believe it is already done, verify it with read-only API calls first, then call complete_task.")


HUMAN_CONTINUE = "Continue."  # 今日の記録の「促す」と同じ中身 (目的を言い直さない)

RESUME_NOTE = ("[OS] The process running this task crashed and was restored by the OS. The apps' state is exactly as "
               "it was after your last executed code block. Python variables were restored when they could be saved; "
               "these were not: {lost}. Continue from where you were with the next ```python code block.")

FREE_PROMPT = ("You have idle time while other work waits. These tasks are still waiting to be started:\n{listing}\n"
               "Use the time for whatever preparation you think is most useful. Pick one task, write 'TASK: <number>' on the "
               "first line, then a short plan (at most 8 numbered lines). Do not write code. Apps available:\n{apps}\n")

PLAN_PROMPT = ("You will later complete this task by calling app APIs with Python. Before starting, write a short plan "
               "(at most 8 numbered lines): which apps you will need, what to look up first (API docs, login, lists), "
               "the main steps, and how you will check that the task is done before calling complete_task. "
               "Do not write code. Apps available:\n{apps}\nTask: {instruction}\n")


# ------------------------------------------------------------------ 仕事 (1 つの用事を回すプロセス)

def snapshot_ns(user_ns, base_keys):
    keep, lost = {}, []
    for k, v in list(user_ns.items()):
        if k in base_keys or k.startswith("_") or k in ("In", "Out", "exit", "quit", "get_ipython"):
            continue
        try:
            pickle.dumps(v)
            keep[k] = v
        except Exception:
            lost.append(k)
    return keep, lost


def worker(a):
    from appworld import AppWorld
    import appworld_run as R

    tdir = os.path.join(a.state, "tasks", a.task)
    os.makedirs(tdir, exist_ok=True)
    J = Journal(os.path.join(a.state, "events.jsonl"))
    parts = set(a.parts.split(",")) - {""}
    st_path = os.path.join(tdir, "state.json")
    st = json.load(open(st_path)) if (a.resume and os.path.exists(st_path)) else None
    t0 = clock()
    world = AppWorld(task_id=a.task, experiment_name=a.experiment, random_seed=100, raise_on_extra_parameters=True)
    base_keys = set(world.shell.user_ns)
    template = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else R.SHORT_PROMPT
    instruction = world.task.instruction
    if st:  # A5: 写しから戻す
        ck = os.path.join(tdir, "ck")
        dst = os.path.join(world.output_checkpoints_directory, "ck")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(ck, dst)
        world.load_state("ck")
        base_keys = set(world.shell.user_ns)
        ns = pickle.load(open(os.path.join(tdir, "ns.pkl"), "rb"))
        world.shell.user_ns.update(ns)
        messages = st["messages"]
        lost = st.get("lost") or []
        messages.append({"role": "user", "content": RESUME_NOTE.format(lost=", ".join(lost) if lost else "none")})
        step, rec = st["step"], st["rec"]
        J.write(ev="restored", task=a.task, step=step, restore_s=round(clock() - t0, 3), lost=len(lost))
    else:
        messages = R.text_to_messages(R.render(template, world.task) + "\n\n")
        if a.hint:  # A17 の確かめ: 台本の人の直し (用事に依らない決まった文) を、用事の最初に渡す
            messages[-1]["content"] = messages[-1]["content"].rstrip() + "\n\nA note from me about how to work: " + a.hint + "\n\n"
        plan_path = os.path.join(tdir, "plan.txt")
        if os.path.exists(plan_path):  # A7 の下調べ
            messages[-1]["content"] = messages[-1]["content"].rstrip() + (
                "\n\nNotes you wrote earlier while preparing (they may be wrong; check the API docs):\n"
                + open(plan_path).read().strip() + "\n\n")
        step = 0
        rec = dict(id=a.task, steps=0, code_steps=0, text_only=0, api_calls=0, read_tokens=0, written_tokens=0,
                   model_s=0.0, exec_s=0.0, delay_s=0.0, checkpoint_s=0.0, signals=0, nudges=0)
        J.write(ev="started", task=a.task, init_s=round(clock() - t0, 3))
    log = os.path.join(world.output_logs_directory, "api_calls.jsonl")
    gate_calls, gated = [], False
    same_run, last_sig = 0, None
    if "H11" in parts:  # H11 の腕 2: 終わりの申告の前に、OS が呼び出しの記録で事実を確かめる (モデルは呼ばない)
        if "LANG" in parts:  # 同じ門を、言語の芯 (lang/) の上で回す。h11_gate と h12_15 の代わりに芯が記録を持つ
            sys.path.insert(0, os.path.join(HERE, "..", "..", "lang"))
            import on_core as h11_gate
        else:
            import h11_gate
        h11_gate.FULL = a.gate_kind in ("h17", "h17h23b")
        h11_gate.recorder(world, gate_calls)
    connected = set(st["connected"]) if st else set()
    stop = "max_steps"
    while step < a.max_steps:
        tm0 = clock()
        J.write(ev="model_start", task=a.task, step=step + 1)
        out, waited = None, 0.0
        while out is None:
            try:
                out = R.chat(a, messages)
            except urllib.error.HTTPError as e:  # 文脈があふれたときなど。続けられない
                if e.code == 503 and waited <= a.model_wait_max:  # 台が立ち上がり中 (Loading model)。落ちたときと同じく待つ
                    if waited == 0:
                        J.write(ev="model_down", task=a.task, step=step + 1, err="HTTP503")
                    REAL_SLEEP(5)
                    waited += 5
                    continue
                try:
                    msg = json.loads(e.read()).get("error", {}).get("message", "")[:120]
                except Exception:
                    msg = ""
                J.write(ev="model_http_error", task=a.task, step=step + 1, code=e.code, msg=msg)
                break
            except Exception as e:  # モデルの台に届かない (落ちた、立て直し中)。仕事を待ちにして、台が戻ったら続ける (A2、A5)
                if waited == 0:
                    J.write(ev="model_down", task=a.task, step=step + 1, err=type(e).__name__)
                if waited > a.model_wait_max:
                    break
                REAL_SLEEP(5)
                waited += 5
        if waited:
            J.write(ev="model_back", task=a.task, step=step + 1, waited_s=waited, ok=out is not None)
        if out is None:
            stop = "model_error"
            J.write(ev="model_error", task=a.task, step=step + 1)
            break
        tm1 = clock()
        u = out.get("usage") or {}
        J.write(ev="model_end", task=a.task, step=step + 1, cache_hit=bool(out.get("cache_hit")), read=u.get("prompt_tokens", 0),
                written=u.get("completion_tokens", 0), cached=(out.get("timings") or {}).get("cache_n", 0))
        step += 1
        rec["steps"] = step
        rec["model_s"] += tm1 - tm0
        rec["read_tokens"] += u.get("prompt_tokens", 0)
        used = u.get("prompt_tokens", 0) + u.get("completion_tokens", 0)
        rec["max_ctx_used"] = max(rec.get("max_ctx_used", 0), used)
        if "R17" in parts and not rec.get("compacted") and a.ctx and used > 0.8 * a.ctx:
            # R17: 文脈の 8 割で 1 回だけ、古い道具の出力を機械的に短くする (最後の 2 つは残す)。次の往復で読み直しが 1 回入る
            outs = [i for i, m in enumerate(messages) if m["role"] == "user" and m["content"].startswith("Output:")]
            for i in outs[:-2]:
                if len(messages[i]["content"]) > 200:
                    messages[i]["content"] = messages[i]["content"][:150] + "\n[older output trimmed by the OS]\n```\n\n"
            rec["compacted"] = step + 1
            J.write(ev="compact", task=a.task, step=step + 1, used=used, trimmed=max(0, len(outs) - 2))
        rec["written_tokens"] += u.get("completion_tokens", 0)
        text = out["choices"][0]["message"].get("content") or ""
        code, fixed = R.extract_code(text)
        messages.append({"role": "assistant", "content": fixed + "\n\n"})
        if not code:  # 文だけの返事。今のチャット型エージェントなら、ここで番が人に戻る
            rec["text_only"] += 1
            if "A1" in parts:
                rec["nudges"] += 1
                J.write(ev="nudge", task=a.task, step=step)
                messages.append({"role": "user", "content": a1_nudge(instruction)})
            else:
                rec["signals"] += 1
                J.write(ev="human_wait", task=a.task, step=step, kind="R")
                messages.append({"role": "user", "content": HUMAN_CONTINUE})
        else:
            rec["code_steps"] += 1
            n0 = R.count_lines(log)
            te0 = clock()
            J.write(ev="exec_start", task=a.task, step=step)
            facts = []
            if "H11" in parts and not gated and "complete_task(" in code:
                claim = {"app": "supervisor", "api": "complete_task", "method": "POST", "ok": True,
                         "data": {"answer": "?"} if "answer=" in code else {}}
                if a.gate_kind in ("h17", "h17h23b"):  # H17: 一部の値 (満杯のまま止めた一覧) が書き込みか答えに使われたときだけ事実を返す
                    import re as _re
                    h12_15 = h11_gate.h12_15 if "LANG" in parts else __import__("h12_15")
                    m = _re.search(r"answer\s*=\s*(.+)\)\s*$", code.strip().splitlines()[-1])
                    if m:
                        try:
                            claim["data"]["answer"] = eval(m.group(1), dict(world.shell.user_ns))  # 変数を読むだけ。API は呼ばない
                        except Exception:
                            pass
                    res = h12_15.analyze(gate_calls + [claim], instruction)
                    if res["h17"]:
                        h11_gate.gate(gate_calls + [claim], facts)
                        facts = [f for f in facts if "full page" in f]
                    if a.gate_kind == "h17h23b" and res["h23b"] and claim["data"].get("answer") != "?":  # H23b: 状態を変える用事に、読み出しに無い答えを付けた
                        facts.append("This task changed app state, and the answer you pass (%r) does not appear in any "
                                     "data you read. If the task does not ask a question, call complete_task without an "
                                     "answer." % (claim["data"].get("answer"),))
                else:
                    h11_gate.gate(gate_calls + [claim], facts)
            if facts:
                gated = True
                rec["gated"] = rec.get("gated", 0) + 1
                J.write(ev="gate", task=a.task, step=step, n=len(facts))
                output = ("The code block above was NOT executed, because it marks the task as complete and the OS found "
                          "facts to check first:\n" + "\n".join("- " + f for f in facts) +
                          "\nIf the task is still done given these facts, call complete_task again.")
            else:
                output = world.execute(code)
            te1 = clock()
            calls = []
            if os.path.exists(log):
                with open(log) as f:
                    calls = [json.loads(x) for x in f.readlines()[n0:] if x.strip()]
            delay, ext, new_apps = 0.0, 0, 0
            for c in calls:  # 外のサービスの遅さ: 1 回ごとの L と、アプリごとの最初の接続 C
                app = c.get("url", "/").strip("/").split("/")[0]
                if app in LOCAL_APPS:
                    continue
                ext += 1
                delay += a.tool_L
                if app not in connected:
                    connected.add(app)
                    new_apps += 1
                    delay += a.tool_C
            if delay:
                J.write(ev="tool_wait", task=a.task, step=step, s=round(delay, 3))
                REAL_SLEEP(delay)  # A2 ではこの間、モデルは別の仕事を進める
            J.write(ev="exec_end", task=a.task, step=step, calls=len(calls), ext=ext, new_apps=new_apps)
            rec["api_calls"] += len(calls)
            rec["exec_s"] += te1 - te0
            rec["delay_s"] += delay
            if world.task_completed():
                stop = "complete_task"
            else:
                if a.max_output_chars and len(output) > a.max_output_chars:
                    output = output[: a.max_output_chars] + "\n[TRUNCATED]"
                if "A15" in parts:  # 同じコードを同じ出力で繰り返している: OS が事実を 1 行足す (止めはしない)
                    sig = (code.strip(), output)
                    same_run = same_run + 1 if sig == last_sig else 1
                    last_sig = sig
                    if same_run >= 3:
                        rec["loops"] = rec.get("loops", 0) + 1
                        J.write(ev="loop", task=a.task, step=step, n=same_run)
                        output += ("\n[OS] You have now run this exact code %d times in a row and got the same output each "
                                   "time. Repeating it will not change anything. Take a different next step toward the goal."
                                   % same_run)
                if "A16" in parts:  # 残りの予算を毎手番 1 行で見せる
                    output += "\n[OS] Steps left: %d of %d." % (a.max_steps - step, a.max_steps)
                messages.append({"role": "user", "content": "Output:\n```\n" + output + ("" if output.endswith("\n") else "\n") + "```\n\n"})
        if "A5" in parts and stop != "complete_task":  # 往復ごとに写す (落ちたら戻すため)
            tc = clock()
            world.save_state("ck")
            ck = os.path.join(tdir, "ck")
            tmp = ck + ".tmp"
            shutil.rmtree(tmp, ignore_errors=True)
            shutil.copytree(os.path.join(world.output_checkpoints_directory, "ck"), tmp)
            ns, lost = snapshot_ns(world.shell.user_ns, base_keys)
            with open(os.path.join(tdir, "ns.pkl.tmp"), "wb") as f:
                pickle.dump(ns, f)
            rec["checkpoint_s"] += clock() - tc
            with open(st_path + ".tmp", "w") as f:
                json.dump(dict(step=step, messages=messages, rec=rec, lost=lost, connected=sorted(connected)), f)
            shutil.rmtree(ck, ignore_errors=True)
            os.replace(tmp, ck)
            os.replace(os.path.join(tdir, "ns.pkl.tmp"), os.path.join(tdir, "ns.pkl"))
            os.replace(st_path + ".tmp", st_path)
        with open(os.path.join(tdir, "progress"), "w") as f:
            f.write(str(step))
        J.write(ev="step_done", task=a.task, step=step)
        if stop == "complete_task":
            break
    ev = world.evaluate()
    rec.update(stop=stop, called_complete=stop == "complete_task", finished=bool(ev.success),
               tests_passed="%d/%d" % (ev.pass_count, ev.num_tests))
    for k in ("model_s", "exec_s", "delay_s", "checkpoint_s"):
        rec[k] = round(rec[k], 2)
    with open(os.path.join(tdir, "result.json"), "w") as f:
        json.dump(rec, f)
    J.write(ev="task_end", task=a.task, stop=stop, finished=rec["finished"], steps=step)
    try:
        world.save_logs()
        world.close()
    except Exception:
        pass  # freezegun の後始末が落ちることがある。結果は書き終えている
    sys.stdout.flush()
    os._exit(0)


# ------------------------------------------------------------------ 監督 (OS の役)

class Supervisor:
    def __init__(self, a, ids):
        self.a, self.ids = a, ids
        self.parts = set(a.parts.split(",")) - {""}
        os.makedirs(a.state, exist_ok=True)
        self.J = Journal(os.path.join(a.state, "events.jsonl"))
        self.k = a.concurrency if "A2" in self.parts else 1
        self.busy = []  # (時刻, モデルが動いているか)
        self.stop_flag = False
        self.plan_slot = self.k  # A7 は別の席を使う

    def worker_cmd(self, tid, slot, resume):
        a = self.a
        cmd = [sys.executable, os.path.abspath(__file__), "worker", "--task", tid, "--state", a.state,
               "--parts", a.parts, "--base-url", a.base_url, "--model", a.model, "--max-steps", str(a.max_steps),
               "--max-tokens", str(a.max_tokens), "--tool-L", str(a.tool_L), "--tool-C", str(a.tool_C),
               "--experiment", "%s_%d" % (a.experiment, slot), "--slot", str(slot),
               "--max-output-chars", str(a.max_output_chars), "--a7-mode", a.a7_mode, "--hint", a.hint, "--ctx", str(a.ctx), "--cache-dir", a.cache_dir if self.k == 1 else "", "--cache-tag", a.cache_tag, "--gate-kind", a.gate_kind, "--model-wait-max", str(a.model_wait_max)]
        if a.prompt_file:
            cmd += ["--prompt-file", a.prompt_file]
        if resume:
            cmd += ["--resume"]
        return cmd

    def sample_slots(self):
        url = self.a.base_url.rstrip("/").rsplit("/v1", 1)[0] + "/slots"
        while not self.stop_flag:
            try:
                s = json.loads(urllib.request.urlopen(url, timeout=2).read())
                b = [bool(x.get("is_processing")) for x in s]
                self.busy.append((clock(), b))
            except Exception:
                pass
            time.sleep(0.25)

    def planner(self, queue, planned):
        """A7: モデルが空いているとき、まだ始めていない用事の段取りを書かせる。"""
        from appworld.task import Task
        import appworld_run as R
        while not self.stop_flag:
            time.sleep(0.5)
            if not self.busy or any(self.busy[-1][1][: self.k]):
                continue
            cand = [t for t in list(queue) if t not in planned]
            if not cand:
                continue
            if self.a.a7_mode == "free":  # 向きを決めない版: まだ始めていない用事の全部を見せ、何を下調べするかもモデルが選ぶ
                listing = "\n".join("%d. %s" % (i + 1, Task.load(t).instruction) for i, t in enumerate(cand))
                task0 = Task.load(cand[0])
                apps = "\n".join("- %s: %s" % (k, v) for k, v in task0.app_descriptions.items())
                msg = [{"role": "user", "content": FREE_PROMPT.format(apps=apps, listing=listing)}]
                tid = None
            else:  # 目的の「次の一歩の候補」から選ぶ版: 一覧で次に始まる用事
                tid = cand[0]
                planned.add(tid)
                task = Task.load(tid)
                apps = "\n".join("- %s: %s" % (k, v) for k, v in task.app_descriptions.items())
                msg = [{"role": "user", "content": PLAN_PROMPT.format(apps=apps, instruction=task.instruction)}]
            t0 = clock()
            self.J.write(ev="plan_start", task=tid)
            body = {"model": self.a.model, "messages": msg, "temperature": 0, "seed": 100, "max_tokens": 200,
                    "id_slot": self.plan_slot}
            try:
                req = urllib.request.Request(self.a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                out = json.loads(urllib.request.urlopen(req, timeout=3600).read())
                text = out["choices"][0]["message"].get("content") or ""
                if tid is None:
                    import re as _re
                    m = _re.search(r"TASK:\s*(\d+)", text)
                    k = int(m.group(1)) - 1 if m else -1
                    if not (0 <= k < len(cand)) or cand[k] in planned:
                        self.J.write(ev="plan_end", task=None, s=round(clock() - t0, 2), used=False,
                                     written=(out.get("usage") or {}).get("completion_tokens", 0))
                        if not m:  # 選べなかった: 同じことを繰り返さないよう、次の用事を印だけ付ける
                            planned.add(cand[0])
                        continue
                    tid = cand[k]
                    planned.add(tid)
                    text = text[m.end():].strip()
                d = os.path.join(self.a.state, "tasks", tid)
                os.makedirs(d, exist_ok=True)
                if tid in queue:  # 始まる前に間に合ったときだけ使う
                    with open(os.path.join(d, "plan.txt"), "w") as f:
                        f.write(text)
                self.J.write(ev="plan_end", task=tid, s=round(clock() - t0, 2), used=tid in queue,
                             written=(out.get("usage") or {}).get("completion_tokens", 0))
            except Exception as e:
                self.J.write(ev="plan_error", task=tid, err=type(e).__name__)

    def read_mode(self):
        try:
            return int(open(self.mode_path).read().strip())
        except Exception:
            return self.a.mode

    def boundary(self, tid, last):
        """A17: 仕事が 1 つ終わった区切り。モードで、止まるか、知らせて進むか、黙って進むかを決める。
        AppWorld の用事には「向きが変わる選択」の区切りがないので、モード 2 はここでは止まらない (0 と 1 の間の扱い)。
        取り返しのつかない操作、お金、公開は、どのモードでも止まる (AppWorld の用事にはないので、ここでは起きない)。"""
        m = self.read_mode()
        r = json.load(open(os.path.join(self.a.state, "tasks", tid, "result.json")))
        summary = "%s: %s, %d steps" % (tid, r["stop"], r["steps"])  # 人に見せる要約 (用事の文面は入れない)
        if last or m in (1, 2, 3):
            self.J.write(ev="notify", task=tid, mode=m, chars=len(summary), last=last)
        if m == 3 and not last:
            self.hold_until = clock() + self.a.human_delay
            self.J.write(ev="human_wait", kind="M3", task=tid, delay=self.a.human_delay)
        else:
            self.J.write(ev="boundary", task=tid, mode=m, stopped=False)

    def run(self):
        a = self.a
        # 続きから: 結果のある用事は飛ばす。途中の用事は、A5 なら写しから、そうでなければ最初から (失った往復を記録)
        queue = [t for t in self.ids if not os.path.exists(os.path.join(a.state, "tasks", t, "result.json"))]
        resumable = set()
        for t in queue:
            prog = os.path.join(a.state, "tasks", t, "progress")
            if os.path.exists(prog):
                if "A5" in self.parts and os.path.exists(os.path.join(a.state, "tasks", t, "state.json")):
                    resumable.add(t)
                    self.J.write(ev="outage", task=t, step=int(open(prog).read() or 0), resume=True)
                else:
                    self.J.write(ev="outage", task=t, step=int(open(prog).read() or 0), resume=False)
                    shutil.rmtree(os.path.join(a.state, "tasks", t), ignore_errors=True)
        planned = set()
        running = {}  # tid -> (proc, slot)
        crashed = set()
        crash_at = {}
        if a.crash_rate > 0:
            for tid in self.ids:
                h = task_hash(tid, "crash")
                if (h % 1000) / 1000 < a.crash_rate:
                    crash_at[tid] = 3 + (h // 1000) % 8  # 3〜10 往復目の後で落とす。全部の腕で同じ
        threads = [threading.Thread(target=self.sample_slots, daemon=True)]
        self.mode_path = os.path.join(a.state, "mode")
        if not os.path.exists(self.mode_path):
            with open(self.mode_path, "w") as f:
                f.write(str(a.mode))
        self.hold_until = None
        if "A7" in self.parts or a.mode == 3:  # モード 3 の待ちの間は、取り消せる下調べだけ進める
            threads.append(threading.Thread(target=self.planner, args=(queue, planned), daemon=True))
        for th in threads:
            th.start()
        self.J.write(ev="run_start", parts=sorted(self.parts), k=self.k, n=len(queue), tool_L=a.tool_L, tool_C=a.tool_C,
                     crash=crash_at, ids=self.ids, max_steps=a.max_steps, max_tokens=a.max_tokens, engine=a.engine_note,
                     prompt=os.path.basename(a.prompt_file or "SHORT_PROMPT"))
        self.J.write(ev="human_wait", kind="G", task=None)  # 最初に用事を渡す 1 回は、どの腕でも人の合図
        first = True
        while queue or running:
            if self.hold_until is not None:  # A17: モード 3 の区切りで人を待っている
                m = self.read_mode()
                if m != 3:
                    self.J.write(ev="mode_release", mode=m)  # 3 から変えたら、待っている区切りはその場で進む
                    self.hold_until = None
                elif clock() >= self.hold_until:
                    self.J.write(ev="human_reply", kind="mode3")
                    self.hold_until = None
            while queue and len(running) < self.k and self.hold_until is None:
                tid = queue.pop(0)
                if not first and "A1" not in self.parts:
                    self.J.write(ev="human_wait", kind="G", task=tid)  # 今のやり方: 次の用事は人が渡す
                first = False
                slot = min(set(range(self.k)) - {s for _, s in running.values()})
                running[tid] = (subprocess.Popen(self.worker_cmd(tid, slot, tid in resumable), stdout=subprocess.DEVNULL,
                                                 stderr=open(os.path.join(a.state, "worker_%s.err" % tid), "a")), slot)
            time.sleep(0.2)
            for tid, (p, slot) in list(running.items()):
                prog = os.path.join(a.state, "tasks", tid, "progress")
                if tid in crash_at and tid not in crashed and os.path.exists(prog):
                    try:
                        n = int(open(prog).read() or 0)
                    except ValueError:
                        n = 0
                    if n >= crash_at[tid]:
                        crashed.add(tid)
                        p.send_signal(signal.SIGKILL)
                        p.wait()
                        self.J.write(ev="crash", task=tid, step=n)
                rc = p.poll()
                if rc is None:
                    continue
                if os.path.exists(os.path.join(a.state, "tasks", tid, "result.json")):
                    del running[tid]
                    self.boundary(tid, last=not queue and not running)
                    continue
                # 落ちた
                if "A5" in self.parts and os.path.exists(os.path.join(a.state, "tasks", tid, "state.json")):
                    self.J.write(ev="respawn", task=tid, resume=True)
                    running[tid] = (subprocess.Popen(self.worker_cmd(tid, slot, True), stdout=subprocess.DEVNULL,
                                                     stderr=open(os.path.join(a.state, "worker_%s.err" % tid), "a")), slot)
                else:
                    self.J.write(ev="human_wait", kind="K", task=tid)  # 人が気づいて最初からやり直させる
                    shutil.rmtree(os.path.join(a.state, "tasks", tid), ignore_errors=True)
                    self.J.write(ev="respawn", task=tid, resume=False)
                    running[tid] = (subprocess.Popen(self.worker_cmd(tid, slot, False), stdout=subprocess.DEVNULL,
                                                     stderr=open(os.path.join(a.state, "worker_%s.err" % tid), "a")), slot)
        self.stop_flag = True
        self.J.write(ev="run_end")
        with open(os.path.join(a.state, "busy.jsonl"), "w") as f:
            for t, b in self.busy:
                f.write(json.dumps([round(t, 2), b]) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "worker", "mode"])
    p.add_argument("value", nargs="?", help="mode のとき: 0 止まらない、1 知らせて進む、2 向きの変わり目だけ止まる、3 区切りで止まる")
    p.add_argument("--mode", type=int, default=0, choices=[0, 1, 2, 3], help="A17: 区切りで止まるかどうか (最初の値)")
    p.add_argument("--human-delay", type=float, default=0, help="モード 3 の区切りで、台本の人が返事をするまでの秒")
    p.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    p.add_argument("--model", default="local")
    p.add_argument("--api-key", default="none")
    p.add_argument("--split", default="dev")
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--limit", type=int)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--parts", default="", help="A1,A2,A5,A7 の組み合わせ。空なら今のやり方")
    p.add_argument("--concurrency", type=int, default=2, help="A2 で同時に持つ用事の数 (llama-server の --parallel 以下)")
    p.add_argument("--crash-rate", type=float, default=0, help="落とす用事の割合 (用事の番号のハッシュで決める。全部の腕で同じ)")
    p.add_argument("--prompt-file")
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--max-output-chars", type=int, default=0)
    p.add_argument("--tool-L", type=float, default=0, help="外のアプリの API 1 回ごとの待ち (秒)")
    p.add_argument("--tool-C", type=float, default=0, help="アプリごとの最初の接続の待ち (秒)")
    p.add_argument("--experiment", default="nonstop")
    p.add_argument("--a7-mode", default="directed", choices=["directed", "free"], help="A7 の待ち時間の仕事: 次の候補から / 何でも")
    p.add_argument("--gate-kind", default="pages", choices=["pages", "h17", "h17h23b"], help="H11 の門の規則: 満杯のページ / H17 (一部の値が使われたときだけ) / H17 と H23b (答えの形)")
    p.add_argument("--cache-dir", default="", help="P19: 返事の記録の置き場 (リポジトリの外)。A2 (同時 2 以上) では使わない")
    p.add_argument("--cache-tag", default="qwen35-4b-q4km-808d1fe-c32768", help="モデル-量子化-エンジンの版-文脈の幅")
    p.add_argument("--ctx", type=int, default=0, help="1 席の文脈の幅 (R17 の 8 割の判定に使う)")
    p.add_argument("--hint", default="", help="A17 の確かめ: 台本の人の直しの文 (用事の最初に渡す)")
    p.add_argument("--engine-note", default="", help="エンジンの版と設定 (記録に残す)")
    p.add_argument("--state", default="nonstop_state")
    p.add_argument("--task")
    p.add_argument("--slot", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--model-wait-max", type=float, default=1800, help="モデルの台に届かないとき、待つ上限 (秒)")
    a = p.parse_args()
    if a.cmd == "mode":  # 一言で切り替える。次の区切りから効く。3 から変えたら、待っている区切りはその場で進む
        with open(os.path.join(a.state, "mode"), "w") as f:
            f.write(str(int(a.value)))
        Journal(os.path.join(a.state, "events.jsonl")).write(ev="mode_change", mode=int(a.value))
        print("mode", a.value)
        return
    if a.cmd == "worker":
        import appworld_run as R
        orig = R.chat

        def chat_slot(args, messages):  # 仕事ごとに席を固定して、KV を席に残す
            if os.environ.get("MURASAKI_MERGE_ROLES"):  # 役が交互でない枠 (Gemma 3) 向け: 続く同じ役の発言を空行でつないで送る (状態には書き戻さない)
                merged = []
                for m_ in messages:
                    if merged and merged[-1]["role"] == m_["role"]:
                        merged[-1] = dict(merged[-1], content=(merged[-1]["content"] or "") + (m_["content"] or ""))
                    else:
                        merged.append(dict(m_))
                messages = merged
            body = {"model": args.model, "messages": messages, "temperature": 0, "seed": 100,
                    "max_tokens": args.max_tokens, "id_slot": args.slot, "cache_prompt": True}
            path = None
            if args.cache_dir:  # P19: 同じ依頼の返事は記録から返す (温度 0、同時 1 のときだけ。A2 では使わない)
                key = hashlib.sha256(json.dumps([args.cache_tag, args.max_tokens, messages], sort_keys=True).encode()).hexdigest()
                path = os.path.join(args.cache_dir, key[:2], key + ".json")
                if os.path.exists(path):
                    out = json.load(open(path))
                    out["cache_hit"] = True
                    return out
            req = urllib.request.Request(args.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            with urllib.request.urlopen(req, timeout=3600) as r:
                out = json.loads(r.read())
            if path:
                os.makedirs(os.path.dirname(path), exist_ok=True)
                with open(path + ".tmp", "w") as f:
                    json.dump(out, f)
                os.replace(path + ".tmp", path)
            return out
        R.chat = chat_slot
        worker(a)
        return
    from appworld import load_task_ids
    ids = a.ids or load_task_ids(a.split)[:: a.every][: a.limit]
    if a.split not in ("train", "dev") and not a.ids:
        sys.exit("調整は train と dev だけ (SPEC 0.1)")
    Supervisor(a, ids).run()


if __name__ == "__main__":
    main()
