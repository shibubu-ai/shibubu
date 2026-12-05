"""解かせる: 1 課題 1 試行を回し、生の記録 (全部) を 1 行の dict にして返す。モデルと環境は差し替え可。

Env (環境): open(task_id) が with で使える session を返す。session は
    messages0 (最初の会話)、execute(code)->出力、completed()->bool、evaluate()->dict、api_calls()->list、gt_api_calls()->list か None
Model (モデル): chat(messages) -> {"content": str, "usage": {"prompt_tokens", "completion_tokens"}}
生の記録には、会話の全文・歩ごとのコードと出力・公式採点の結果・穴の検査の結果を残す。選別 (成功だけ) や形の変換は後 (convert.py)。
失敗した軌跡も捨てず、誤りの歩に印 (marks) を付ける: exec_error (実行が例外)、no_code、wrote_repeat (前と同じ書き込み)、completed_wrong (採点に落ちた軌跡の完了宣言の歩)。
"""
import hashlib, json, re, subprocess, urllib.request, os

from . import holes
from .leak import scenario_of

SCHEMA = "murasaki.datagen/1"
HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.abspath(os.path.join(HERE, "..", ".."))
_FULL = re.compile(r"```python\n(.*?)```", re.S)
_PART = re.compile(r".*```python\n(.*)", re.S)


def extract_code(text):
    """公式の ReAct と同じ: 最初のコードの塊だけ使い、後ろは捨てる。戻り値 (コード, 会話に残す本文)。"""
    m = _FULL.search(text)
    if m:
        return m.group(1).strip(), text[:m.end()]
    m = _PART.match(text)
    return (m.group(1).strip(), text + "\n```") if m else ("", text)


def git_info():
    def g(*a):
        try:
            return subprocess.run(["git", "-C", REPO, *a], capture_output=True, text=True, timeout=30).stdout.strip()
        except Exception:
            return ""
    return {"commit": g("rev-parse", "--short=10", "HEAD"), "commit_dirty": bool(g("status", "--porcelain"))}


def http_chat(base_url, model, temperature=0.0, seed=100, max_tokens=1024, api_key="none", timeout=3600):
    def chat(messages):
        body = {"model": model, "messages": messages, "temperature": temperature, "seed": seed, "max_tokens": max_tokens}
        req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json", "Authorization": "Bearer " + api_key})
        with urllib.request.urlopen(req, timeout=timeout) as r:
            out = json.loads(r.read())
        return {"content": out["choices"][0]["message"].get("content") or "", "usage": out.get("usage") or {}}
    return chat


def solve_task(env, task_id, chat, split, attempt=0, max_steps=50, max_output_chars=0, source=None, prompt_sha="", gate=None,
               lenient_holes=False, meter=None):
    if gate is not None:
        gate.check(task_id, split)  # 解かせる前にも通す (--ids で直に指定しても迂回できない)
    rec = {"schema": SCHEMA, "task_id": task_id, "scenario": scenario_of(task_id), "split": split, "attempt": attempt,
           "source": source or {}, "prompt_sha": prompt_sha, **git_info(), "steps": [], "stop": "max_steps", "called_complete": False}
    if meter:
        meter.begin(task_id)
    with env.open(task_id) as s:
        messages = s.messages0
        seen_calls = 0
        calls_all = []
        for n in range(1, max_steps + 1):
            try:
                out = chat(messages)
            except Exception as e:  # 台の故障。記録に残して止める (その軌跡は選別で落ちる)
                rec["stop"] = "model_error_" + type(e).__name__
                break
            code, fixed = extract_code(out["content"])
            messages.append({"role": "assistant", "content": fixed + "\n\n"})
            output = s.execute(code) if code else "Execution failed. No ```python code block found in the reply."
            now = s.api_calls()
            new, seen_calls = now[seen_calls:], len(now)
            prior = calls_all[:]
            calls_all += new
            marks = []
            if not code: marks.append("no_code")
            if output.startswith("Execution failed"): marks.append("exec_error")
            have = {holes._key(p) for p in holes.writes(prior)}
            for c in holes.writes(new):  # この歩の中での繰り返しも数える
                if holes._key(c) in have: marks.append("wrote_repeat"); break
                have.add(holes._key(c))
            u = out.get("usage") or {}
            rec["steps"].append({"n": n, "code": code, "output": output, "marks": marks, "api_calls": len(new),
                                 "read_tokens": u.get("prompt_tokens", 0), "written_tokens": u.get("completion_tokens", 0)})
            if meter:
                meter.turn(u.get("prompt_tokens", 0), u.get("completion_tokens", 0))
            if s.completed():
                rec["stop"], rec["called_complete"] = "complete_task", True
                break
            if max_output_chars and len(output) > max_output_chars:
                output = output[:max_output_chars] + "\n[TRUNCATED]"
            messages.append({"role": "user", "content": "Output:\n```\n" + output + ("" if output.endswith("\n") else "\n") + "```\n\n"})
        ev = s.evaluate()  # 公式採点器の結果をそのまま (自前で採点し直さない)。失敗の中身 (正解を含む trace) は持たない
        rec["official"] = {"success": bool(ev["success"]), "pass_count": ev.get("pass_count"), "num_tests": ev.get("num_tests"),
                           "passes": ev.get("passes", []), "failures": ev.get("failures", [])}
        reasons = holes.check(calls_all, s.gt_api_calls(), task_id, lenient_holes)
        rec["hole"] = {"ok": not reasons, "reasons": reasons, "writes": len(holes.writes(calls_all)),
                       "gt_writes": None if s.gt_api_calls() is None else len(holes.writes(s.gt_api_calls()))}
        rec["messages"] = messages
        if not rec["official"]["success"] and rec["called_complete"]:
            rec["steps"][-1]["marks"].append("completed_wrong")
        errs = [x["n"] for x in rec["steps"] if "exec_error" in x["marks"]]
        rec["first_error_step"] = errs[0] if errs else None
    if meter:
        meter.end(rec["official"]["success"] and rec["hole"]["ok"], "AppWorld 公式 evaluate + 穴の検査 (datagen)", stop=rec["stop"],
                  extra={"hole": rec["hole"]["reasons"]})
    return rec


def accepted(rec):
    """残す軌跡の条件: 公式が通し、完了を宣言し、穴を使っていない。混入検査は別 (Gate) で、書き出しのとき必ず通す。"""
    return bool(rec["official"]["success"] and rec["called_complete"] and rec["hole"]["ok"])
