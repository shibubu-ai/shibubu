"""SPEC 12.5 の 1 と 2 (重ねる) を AppWorld で測る。

モデルが呼び出しを書いている最中から、OS が次の段を始める形を、待つ形と同じ用事・同じ出力で比べる。

段 (--overlap):
  O0  今のやり方。モデルが書き終えるまで待ち、コードの塊を丸ごと実行する。
  O1  起こす (12.5 の 1)。`apis.<app>.` が書かれた時点で、そのアプリの接続と認証の待ち (C) を始める。
  O2  先に読む (12.5 の 2)。O1 に加えて、書き終わった文 (一番外の文) から順に、影の名前空間で先に実行する。
      読むだけの API (GET) とログインだけを実際に呼び、結果を取っておく。変える API (POST、PUT、PATCH、DELETE)
      に当たったら、その用事のその往復では先走りを止める。塊が書き終わったら、本物の実行は今までと同じく
      塊を丸ごと 1 回で行い、取っておいた結果があれば待たずに返す。塊が構文の誤りで実行されなければ、
      取っておいた結果は捨てる。本物の実行で変える API を呼んだら、取っておいた結果は全部捨てる (古くなるため)。
  O3  決まりを破る比較用。O2 で、変える API も先に呼ぶ。12.5 の 5 (変える操作は先走らない) の値段を見るため。

これとは別に --cut を付けると、最初のコードの塊が閉じた時点でモデルの生成を止める。公式の手順は最初の塊の
後ろを捨てるので、会話の履歴は変わらない (書くトークンだけが減る)。

道具の遅さ (--latency L --connect C):
  AppWorld の API はすべて同じ機械の中で動くので、道具の時間は 0.1% しかない。外のサービスを呼ぶ道具を
  まねるため、メールや買い物など 9 つのアプリの API 1 回ごとに L 秒、アプリごとの最初の 1 回に C 秒
  (接続と認証) を、実際に待つ (time.sleep)。api_docs と supervisor (本人の手帳) は手元にあるものとして待たない。

モデルの出力の取り方:
  --base-url  llama-server に流しで頼む (本物)。--trace-out に、往復ごとのトークンの到着時刻を残す。
  --replay    --trace-out で残した記録を、同じ時刻で流し直す。モデルは動かさない。温度 0 なので、
              道具の結果が同じなら出力も同じになる (往復ごとに会話の指紋を照らし合わせ、違えば止める)。
              --speed で、書く速さを何倍にしたときの見込みも出せる (例えば 4090 の見込み)。

記録には用事の文面も解も入れない (AppWorld の決まり)。--trace-out にはモデルの出力が入るので、
リポジトリの外に置く。
"""
import argparse
import ast
import copy
import hashlib
import json
import os
import queue
import re
import sys
import threading
import time
import types
import urllib.request

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "person-yardstick"))
from appworld_run import render, text_to_messages, extract_code, count_lines  # noqa: E402

from appworld import AppWorld, load_task_ids  # noqa: E402
from appworld.requester import _get_api_name_to_doc  # noqa: E402

LOCAL_APPS = {"api_docs", "supervisor"}
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench", "variants"))
try:
    from pager import PAGER, NOTE as PAGER_NOTE  # 計測台の pager と同じ前置き
    from _h23b import H23B
except Exception:
    PAGER, PAGER_NOTE, H23B = "", "", ""
_sleep = time.sleep  # AppWorld は実行中に time.sleep を空にするので、先に本物を持っておく


def clock():
    return time.clock_gettime(time.CLOCK_MONOTONIC)  # freezegun に止められない時計


# ---------------------------------------------------------------- 道具の遅さ

class Latency:
    """アプリごとの接続 (C) と、1 回ごとの遅さ (L) を実際に待つ。"""

    def __init__(self, L, C):
        self.L, self.C = L, C
        self.ready_at = {}  # アプリ -> 接続が済む時刻
        self.waited = 0.0
        self.waited_write = 0.0  # 変える API で待った分 (残りは読む API)

    def wake(self, app):
        """12.5 の 1: 呼ぶ前に接続を始めておく。"""
        if app in LOCAL_APPS or app in self.ready_at:
            return False
        self.ready_at[app] = clock() + self.C
        return True

    def wait(self, app, write=False):
        if app in LOCAL_APPS:
            return
        t = clock()
        if app not in self.ready_at:
            self.ready_at[app] = t + self.C
        d = max(0.0, self.ready_at[app] - t) + self.L
        if os.environ.get("OVERLAP_DEBUG"):
            print("WAIT", app, round(d, 2), file=sys.stderr)
        if d > 0:
            _sleep(d)
            self.waited += d
            if write:
                self.waited_write += d


def api_method(app, api):
    try:
        return _get_api_name_to_doc(app, include_private_apis=True)[api]["method"].lower()
    except Exception:
        return "?"


def key_of(app, api, data):
    return (app, api, json.dumps(data, sort_keys=True, default=str))


class StopSpec(BaseException):
    """先走りを止める合図。モデルのコードの try/except に食われないよう BaseException にする。"""


# ---------------------------------------------------------------- 先に読む (影の実行)

class Shadow:
    """書き終わった文を、本物と切り離した名前空間で先に実行し、読むだけの API の結果を取っておく。"""

    def __init__(self, world, lat, allow_write=False):
        self.world, self.lat, self.allow_write = world, lat, allow_write
        self.cache = {}
        self.stats = dict(stmts=0, calls=0, writes=0, stopped=None)
        self.ns = self._copy_ns(world.shell.user_ns)
        self.done_stmts = 0
        self.stopped = False

    def _copy_ns(self, real):
        ns = {}
        skip = {"apis", "requester", "In", "Out", "_ih", "_oh", "_dh", "exit", "quit", "get_ipython"}
        for k, v in real.items():
            if k in skip or (k.startswith("_") and k not in ("__builtins__",)):
                continue
            if isinstance(v, types.ModuleType):
                ns[k] = v
                continue
            if isinstance(v, types.FunctionType):
                ns[k] = v  # 後で globals を影に差し替える
                continue
            try:
                ns[k] = copy.deepcopy(v)
            except Exception:
                pass  # 写せないものは影に入れない (使う文は NameError で止まる)
        for k, v in list(ns.items()):
            if isinstance(v, types.FunctionType) and v.__globals__ is real:
                ns[k] = types.FunctionType(v.__code__, ns, v.__name__, v.__defaults__, v.__closure__)
        ns["__builtins__"] = real.get("__builtins__", __builtins__)
        ns["print"] = lambda *a, **k: None
        ns["apis"] = _ShadowApis(self)
        return ns

    def call(self, app, api, kw):
        m = api_method(app, api)
        if m != "get" and api != "login" and not self.allow_write:
            self.stats["stopped"] = "write:%s.%s" % (app, api)
            raise StopSpec()
        k = key_of(app, api, kw)
        if k in self.cache:
            return copy.deepcopy(self.cache[k])
        self.lat.wait(app, write=(m != "get" and api != "login"))
        r = self.world._real_request(_app_name=app, _api_name=api, **copy.deepcopy(kw))  # 待ちは上で済ませた
        self.stats["calls"] += 1
        if m != "get" and api != "login":
            self.stats["writes"] += 1
            # 変える操作を先に済ませた: 本物の実行では、同じ呼び出しを 1 回だけ結果で返す
            self.cache[k] = ("__once__", r)
            return copy.deepcopy(r)
        self.cache[k] = r
        return copy.deepcopy(r)

    def run(self, stmt_src):
        if self.stopped:
            return
        try:
            exec(compile(stmt_src, "<shadow>", "exec"), self.ns)
            self.stats["stmts"] += 1
        except StopSpec:
            self.stopped = True
        except Exception as e:  # 本物でも同じ誤りになるはず。ここから先は読まない
            self.stats["stopped"] = self.stats["stopped"] or "error:" + type(e).__name__
            self.stopped = True


class _ShadowApis:
    def __init__(self, sh):
        self._sh = sh

    def __getattr__(self, app):
        sh = self._sh

        class _App:
            def __getattr__(self, api):
                def f(**kw):
                    kw.pop("raise_on_failure", None)
                    return sh.call(app, api, kw)
                return f
        return _App()


def final_statements(code):
    """流れてきたコードのうち、もう変わらない一番外の文を返す (行の頭が 0 桁で始まる次の文があるもの)。"""
    lines = code.split("\n")  # 最後の行はまだ途中かもしれない
    cont = ("else", "elif", "except", "finally", "case")

    def starts_stmt(i, ln):
        if not ln or ln[0].isspace() or ln.startswith(("#", ")", "]", "}")):
            return False
        if ln.startswith(cont):
            return False
        if i == len(lines) - 1 and any(k.startswith(ln) for k in cont):
            return False  # 書きかけの「el」は else になるかもしれない
        return True
    starts = [i for i, ln in enumerate(lines) if starts_stmt(i, ln)]
    for s in reversed(starts):
        if s == 0:
            break
        src = "\n".join(lines[:s]) + "\n"
        try:
            mod = ast.parse(src)
        except SyntaxError:
            continue
        return [ast.get_source_segment(src, n) for n in mod.body]
    return []


# ---------------------------------------------------------------- モデルの出力 (本物 / 流し直し)

def stream_live(a, messages, q, stop_flag):
    body = {"model": a.model, "messages": messages, "temperature": 0, "seed": 100, "max_tokens": a.max_tokens,
            "stream": True, "stream_options": {"include_usage": True}}
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            for raw in r:
                if stop_flag.is_set():
                    break  # 接続を切ると llama-server は生成を止める
                line = raw.decode().strip()
                if not line.startswith("data:"):
                    continue
                data = line[5:].strip()
                if data == "[DONE]":
                    break
                ev = json.loads(data)
                if ev.get("choices"):
                    piece = ev["choices"][0].get("delta", {}).get("content") or ""
                    if piece:
                        q.put(("tok", clock(), piece))
                if ev.get("usage") or ev.get("timings"):
                    q.put(("usage", clock(), {"usage": ev.get("usage"), "timings": ev.get("timings")}))
    except Exception as e:
        q.put(("error", clock(), repr(e)))
    q.put(("end", clock(), None))


def stream_replay(rec, speed, q, stop_flag):
    t0 = clock()
    for t, piece in rec["chunks"]:
        d = t0 + t / speed - clock()
        if d > 0:
            _sleep(d)
        if stop_flag.is_set():
            break
        q.put(("tok", clock(), piece))
    q.put(("usage", clock(), {"usage": rec.get("usage"), "timings": rec.get("timings")}))
    q.put(("end", clock(), None))


def fingerprint(messages):
    return hashlib.sha256(json.dumps(messages, ensure_ascii=False).encode()).hexdigest()[:16]


# ---------------------------------------------------------------- 1 件の用事

def procs_text(a, tid):
    """W5: OS が持っている手順を、指示文の最後に足す文にする。"""
    if not a.procs:
        return "", ""
    lib = [json.loads(l) for l in open(a.procs)]
    scen = tid.split("_")[0]
    if a.procs_exclude == "same":
        lib = [p for p in lib if p["task"] != tid]
    elif a.procs_exclude == "scenario":  # 初めての用事: 同じ場面からは使わない
        lib = [p for p in lib if p["task"].split("_")[0] != scen]
    elif a.procs_exclude == "for":  # U3: この用事のために選んだ手本だけ
        lib = [p for p in lib if p.get("for") == tid]
    elif a.procs_exclude == "other":  # 2 回目: 同じ場面の別の変形からだけ使う
        lib = [p for p in lib if p["task"].split("_")[0] == scen and p["task"] != tid]
    if a.procs_apps:  # 用事で使えるアプリに関係する手順だけ
        lib = [p for p in lib if not p.get("apps") or set(p["apps"]) <= set(a._apps)]
    if not lib:
        return "", ""
    if a.procs_mode == "t":  # 1 文の手引き (X8)。コードは渡さない
        body = "\n".join("- " + p["text"] for p in lib)
        return ("\n\nHow similar tasks were done before (API steps, values differ):\n" + body + "\n"), ""
    if a.procs_mode == "u":  # U: 前に似た用事を終えた手順 (コード) を最初に見せ、違う所だけ直させる
        body = "\n\n".join(p["code"] for p in lib)
        return ("\n\nA similar task was completed before with the following code. Reuse it and change only what differs for this task:\n"
                "```python\n" + body + "\n```\n"), ""
    if a.procs_mode == "e":  # U3: 別の用事を解いたお手本のコードを手本として見せる
        body = "\n\n".join(p["code"] for p in lib)
        return ("\n\nHere is an example of code that correctly solved a different task in this environment. "
                "Use it as a reference for how to use the APIs:\n```python\n" + body + "\n```\n"), ""
    if a.procs_mode == "a":  # 前にうまく動いたコードを、そのまま見せる (写すのはモデル)
        body = "\n\n".join("# from an earlier task\n" + p["code"] for p in lib)
        return ("\n\nCode that ran successfully in earlier tasks (reuse what fits, adapt the values):\n"
                "```python\n" + body + "\n```\n"), ""
    # b: 名前で呼ぶ。中身は REPL に先に定義し、指示文には呼び方と一行の説明だけを見せる
    sigs = "\n".join("- %s: %s" % (p["signature"], p["doc"]) for p in lib)
    code = "\n\n".join(p["code"] for p in lib)
    return ("\n\nThese functions are already defined in the REPL (written by you in earlier tasks). "
            "Call them by name instead of rewriting the same steps:\n" + sigs + "\n"), code


def run_task(tid, a, template, steps_file, trace_in, trace_out, dump=None):
    lat = Latency(a.latency, a.connect)
    t0 = clock()
    rec = dict(id=tid, overlap=a.overlap, cut=a.cut, latency=a.latency, connect=a.connect, speed=a.speed,
               finished=False, called_complete=False, stop="max_steps", steps=0, api_calls=0,
               written_tokens=0, gen_s=0.0, exec_s=0.0, tool_wait_s=0.0, spec_calls=0, spec_hits=0,
               spec_discard=0, spec_writes=0, diverged=False)
    kw_world = {"add_login_shortcut": True, "allow_datetime_change": True} if a.procs else {}  # お手本の解の関数が使う近道
    world_tid = a._practice[tid]["world"] if a.practice else tid
    with AppWorld(task_id=world_tid, experiment_name=a.experiment + "_" + tid, random_seed=100, raise_on_extra_parameters=True, **kw_world) as world:
        if a.practice:  # W5 (d): 練習の課題。世界は train の用事のものを借り、依頼文だけ差し替える
            world.task.instruction = a._practice[tid]["instruction"]
        real_request = world.requester.request
        state = {"cache": {}, "hits": 0}

        def request(_app_name, _api_name, **kw):  # 本物の実行が通る口
            kw2 = {k: v for k, v in kw.items() if k not in ("raise_on_failure", "client", "show", "track")}
            k = key_of(_app_name, _api_name, kw2)
            c = state["cache"]
            if k in c:
                v = c[k]
                if isinstance(v, tuple) and v and v[0] == "__once__":
                    del c[k]
                    v = v[1]
                state["hits"] += 1
                return copy.deepcopy(v)
            is_write = api_method(_app_name, _api_name) != "get" and _api_name != "login"
            if is_write:
                c.clear()
            lat.wait(_app_name, write=is_write)
            return real_request(_app_name=_app_name, _api_name=_api_name, **kw)

        world.requester.request = request
        world._real_request = real_request
        messages = text_to_messages(render(template, world.task) + "\n\n")
        a._apps = list(world.task.allowed_apps) if hasattr(world.task, "allowed_apps") else []
        if a.pager or a.h23b:
            for m in messages:  # pager.py の rewrite_messages と同じ (最初の利用者の発言の後ろに 1 行)
                if m.get("role") == "user":
                    m["content"] = m["content"].rstrip() + PAGER_NOTE + "\n\n"
                    break
        extra, pre = procs_text(a, tid)
        if extra:
            messages[-1]["content"] = messages[-1]["content"].rstrip("\n") + extra + "\n\n"
        if pre:
            world.shell.run_cell(pre)  # 定義だけ。API は呼ばない
        rec["procs_prompt_chars"] = len(extra)
        proc_names = re.findall(r"^def (\w+)\(", pre, flags=re.M) if pre else []
        rec["procs_defined"] = len(proc_names)
        rec["procs_called"] = 0
        log = os.path.join(world.output_logs_directory, "api_calls.jsonl")
        turns = (trace_in or {}).get(tid, [])
        for step in range(1, a.max_steps + 1):
            fp = fingerprint(messages)
            q, stop_flag = queue.Queue(), threading.Event()
            if a.replay:
                if step > len(turns) or turns[step - 1]["fp"] != fp:
                    rec["diverged"], rec["stop"] = True, "replay_diverged"
                    break
                th = threading.Thread(target=stream_replay, args=(turns[step - 1], a.speed, q, stop_flag), daemon=True)
            else:
                th = threading.Thread(target=stream_live, args=(a, messages, q, stop_flag), daemon=True)
            t_req = clock()
            th.start()
            text, chunks, usage, err = "", [], {}, None
            shadow, t_close = None, None
            seen_apps, done_n = set(), 0
            ended = False
            while not ended:
                try:
                    kind, t, val = q.get(timeout=0.05)
                except queue.Empty:
                    kind = None
                if kind == "tok":
                    text += val
                    chunks.append((round(t - t_req, 4), val))
                elif kind == "usage":
                    usage = val
                elif kind == "error":
                    err = val
                elif kind == "end":
                    ended = True
                if t_close is None and "```python\n" in text:
                    body = text.split("```python\n", 1)[1]
                    closed = "```" in body
                    code_part = body.split("```", 1)[0] if closed else body
                    if a.overlap >= 1:
                        for app in set(_apps_in(code_part)) - seen_apps:
                            seen_apps.add(app)
                            lat.wake(app)
                    if closed:
                        t_close = clock()
                        if a.cut:
                            stop_flag.set()
                            ended = True
                    elif a.overlap >= 2:
                        if shadow is None:
                            shadow = Shadow(world, lat, allow_write=a.overlap >= 3)
                        fin = final_statements(code_part)
                        # 1 回に 1 文だけ実行して、次のトークンを受け取りに戻る
                        if len(fin) > done_n and not shadow.stopped:
                            if os.environ.get("OVERLAP_DEBUG"):
                                print("SPEC start %.2f" % (clock() - t_req), file=sys.stderr)
                            shadow.run(fin[done_n])
                            if os.environ.get("OVERLAP_DEBUG"):
                                print("SPEC end %.2f" % (clock() - t_req), file=sys.stderr)
                            done_n += 1
            # 塊が閉じた後も、書き終わったのに未実行の文が残っていれば、本物の実行に任せる
            th.join(timeout=1)
            t_gen_end = clock()
            if os.environ.get("OVERLAP_DEBUG"):
                print("TURN close %.2f end %.2f last_chunk %.2f" % ((t_close or 0) - t_req, t_gen_end - t_req, chunks[-1][0] if chunks else -1), file=sys.stderr)
            if err:
                rec["stop"] = "model_error"
                break
            if trace_out is not None:
                trace_out.write(json.dumps({"id": tid, "step": step, "fp": fp, "chunks": chunks,
                                            "usage": usage.get("usage"), "timings": usage.get("timings")}) + "\n")
                trace_out.flush()
            code, fixed = extract_code(text)
            if proc_names:
                rec["procs_called"] += sum(1 for n in proc_names if re.search(r"\b%s\(" % n, code))
            messages.append({"role": "assistant", "content": fixed + "\n\n"})
            state["cache"], state["hits"] = (shadow.cache if shadow else {}), 0
            calls_before, t1 = count_lines(log), clock()
            pre_code = PAGER
            if a.h23b:
                pre_code = PAGER + "\nMODE = %r\nREPEAT = False\n" % a.h23b + H23B
            output = world.execute((pre_code + "\n" + code) if ((a.pager or a.h23b) and code) else code)
            t_exec_end = clock()
            if dump is not None:
                dump.write(json.dumps({"id": tid, "step": step, "code": code, "output": output[:4000]}) + "\n")
                dump.flush()
            if output.startswith("Execution failed. Traceback:\nSyntax error") and shadow and shadow.cache:
                rec["spec_discard"] += 1
            calls = count_lines(log) - calls_before
            u = usage.get("usage") or {}
            gen_s = (t_close if (a.cut and t_close) else t_gen_end) - t_req
            row = dict(id=tid, step=step, written_tokens=u.get("completion_tokens", 0),
                       read_tokens=u.get("prompt_tokens", 0),
                       gen_s=round(t_gen_end - t_req, 3), close_s=round((t_close or t_gen_end) - t_req, 3),
                       exec_s=round(t_exec_end - t1, 3), turn_s=round(t_exec_end - t_req, 3), api_calls=calls,
                       spec_stmts=shadow.stats["stmts"] if shadow else 0,
                       spec_calls=shadow.stats["calls"] if shadow else 0, spec_hits=state["hits"],
                       spec_writes=shadow.stats["writes"] if shadow else 0,
                       spec_stop=shadow.stats["stopped"] if shadow else None,
                       failed=output.startswith("Execution failed"),
                       out_hash=hashlib.sha256(output.encode()).hexdigest()[:12])
            if steps_file:
                steps_file.write(json.dumps(row) + "\n")
                steps_file.flush()
            rec["steps"] += 1
            rec["api_calls"] += calls
            rec["written_tokens"] += row["written_tokens"]
            rec["gen_s"] += gen_s
            rec["exec_s"] += row["exec_s"]
            rec["spec_calls"] += row["spec_calls"]
            rec["spec_hits"] += row["spec_hits"]
            rec["spec_writes"] += row["spec_writes"]
            rec.setdefault("out_hashes", []).append(row["out_hash"])
            if world.task_completed():
                rec["stop"], rec["called_complete"] = "complete_task", True
                break
            messages.append({"role": "user", "content": "Output:\n```\n" + output + ("" if output.endswith("\n") else "\n") + "```\n\n"})
        world.requester.request = real_request  # 採点の API 呼び出しは待たせない
        if a.practice:  # 練習の課題には採点がない。門 (practice.py) で確かめる
            rec["finished"], rec["tests_passed"] = None, ""

        else:
            ev = world.evaluate()
            rec["finished"] = bool(ev.success)
            rec["tests_passed"] = "%d/%d" % (ev.pass_count, ev.num_tests)
        rec["tool_wait_s"] = round(lat.waited, 2)
        rec["tool_wait_write_s"] = round(lat.waited_write, 2)
        world.save_logs()
    rec["seconds"] = round(clock() - t0, 2)
    rec["out_hash"] = hashlib.sha256("".join(rec.pop("out_hashes", [])).encode()).hexdigest()[:12]
    for k in ("gen_s", "exec_s"):
        rec[k] = round(rec[k], 2)
    return rec


def _apps_in(code):
    import re
    return re.findall(r"apis\.(\w+)\.", code)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url")
    p.add_argument("--model", default="local")
    p.add_argument("--split", default="dev")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--limit", type=int)
    p.add_argument("--every", type=int, default=1)
    p.add_argument("--prompt-file", required=True)
    p.add_argument("--max-steps", type=int, default=50)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--overlap", type=int, default=0, choices=[0, 1, 2, 3])
    p.add_argument("--cut", action="store_true")
    p.add_argument("--latency", type=float, default=0.0, help="API 1 回ごとの遅さ (秒)")
    p.add_argument("--connect", type=float, default=0.0, help="アプリごとの最初の接続と認証 (秒)")
    p.add_argument("--replay", help="--trace-out で残した記録を流し直す")
    p.add_argument("--speed", type=float, default=1.0, help="流し直しの速さの倍率")
    p.add_argument("--trace-out")
    p.add_argument("--experiment", default="overlap")
    p.add_argument("--out", required=True)
    p.add_argument("--dump", help="往復ごとのコードと出力 (リポジトリの外に置く)")
    p.add_argument("--procs", help="W5: OS が持つ手順 (induce.py の出力)")
    p.add_argument("--practice", help="W5 (d): 練習の課題 (practice.py の出力)")
    p.add_argument("--procs-mode", default="b", choices=["a", "b", "t", "u", "e"])
    p.add_argument("--h23b", choices=["back", "clear"], help="bench/variants/_h23b.py の答えの形の門を pager に重ねる")
    p.add_argument("--pager", action="store_true", help="bench/variants/pager.py と同じ: page_index を省くと全ページをつないで返す")
    p.add_argument("--procs-apps", action="store_true", help="用事で使えるアプリの手順だけ見せる")
    p.add_argument("--procs-exclude", default="none", choices=["none", "same", "scenario", "other", "for"])
    p.add_argument("--steps-out")
    a = p.parse_args()
    template = open(a.prompt_file, encoding="utf-8").read()
    a._practice = {}
    if a.practice:
        a._practice = {r["id"]: r for r in map(json.loads, open(a.practice))}
    ids = a.ids or (list(a._practice) if a.practice else load_task_ids(a.split)[:: a.every][: a.limit])
    trace_in = None
    if a.replay:
        trace_in = {}
        for line in open(a.replay):
            r = json.loads(line)
            trace_in.setdefault(r["id"], []).append(r)
        for v in trace_in.values():
            v.sort(key=lambda r: r["step"])
        ids = [i for i in ids if i in trace_in]
    trace_out = open(a.trace_out, "a") if a.trace_out else None
    steps_file = open(a.steps_out, "a") if a.steps_out else None
    dump = open(a.dump, "a") if a.dump else None
    with open(a.out, "a") as f:
        for tid in ids:
            rec = run_task(tid, a, template, steps_file, trace_in, trace_out, dump)
            f.write(json.dumps(rec) + "\n")
            f.flush()
            print(json.dumps(rec), flush=True)


if __name__ == "__main__":
    main()
