"""公開の用事の束 AppWorld で、手元のモデルが用事を終える割合と、その中身を取る。

人の段の物差し (docs/person-yardstick.md) の A (終わったか) と E (機械の段へのつなぎ) を、
公開値と同じ課題・同じ指標 (TGC、SGC) で出すための道具。

手順は AppWorld 公式の「ReAct コードエージェント」(experiments/code/simplified/react_code_agent.py) を
そのまま写している: 1 往復に Python のコードを 1 つ書かせ、AppWorld の中で実行し、出力を返す。
公式の実装は GitHub 版 (0.2.0.dev0) でしか動かないので、PyPI 版 (0.1.3.post1) で動く形にした。
モデルは OpenAI 互換の口なら何でもよい (llama-server、vLLM、外のサービス)。

準備と決まりは同じ場所の APPWORLD.md にある。使い方 (./data のある場所で):

  python3 appworld_run.py --base-url http://127.0.0.1:8099/v1 --split dev --limit 6 \
      --prompt-file <appworld の写し>/experiments/prompts/react_code_agent/instructions.txt \
      --experiment qwen35_4b_dev --out run.jsonl --steps-out steps.jsonl

出力には用事の文面も解も入れない (AppWorld の決まり)。入るのは用事の番号と数字だけ。
"""
import hashlib
import argparse
import json
import os
import re
import statistics as st
import urllib.error
import urllib.request

import time as _time
_REAL_SLEEP = _time.sleep  # AppWorld は実行中に time.sleep を何もしない関数に差し替えるので、本物を先に持っておく (implementer 5 の指摘)

from appworld import AppWorld, load_task_ids

# --prompt-file を渡さないときの短い指示。公式の指示文 (手本つき、約 2,900 トークン) の要点だけ。
# 公開値と比べるときは、公式の指示文を --prompt-file で渡す。
SHORT_PROMPT = """USER:
I am your supervisor, and you are an AI Assistant whose job is to complete my day-to-day tasks fully autonomously, by calling app APIs with Python.

Rules:
- Reply with one ```python code block per turn. It is executed in a Python REPL and you get its printed output back. Variables persist between turns.
- Call APIs as apis.<app_name>.<api_name>(**arguments) and print(...) the results. Use only these APIs, not other Python packages.
- Discover APIs first: apis.api_docs.show_app_descriptions(), apis.api_docs.show_api_descriptions(app_name=...), apis.api_docs.show_api_doc(app_name=..., api_name=...). Always read an API's doc before calling it.
- My passwords and personal details are in the supervisor app (apis.supervisor.show_account_passwords()). Log in to an app to get an access_token. People I mention are in my phone contacts.
- Never guess values or leave placeholders. Never ask me anything; decide yourself.
- Many list APIs are paginated (page_index). Go through all pages.
- When the task is done, call apis.supervisor.complete_task(answer=<answer>) (omit answer if none is needed). Keep the answer minimal: just the entity or number.
  If it cannot be done, call apis.supervisor.complete_task(status="fail").

My name is: {{ main_user.first_name }} {{ main_user.last_name }}. My personal email is {{ main_user.email }} and phone number is {{ main_user.phone_number }}.
Task: {{ instruction }}
"""
FULL_CODE = r"```python\n(.*?)```"
PARTIAL_CODE = r".*```python\n(.*)"


def render(template, task):
    sup = task.supervisor
    apps = json.dumps([{"name": k, "description": v} for k, v in task.app_descriptions.items()], indent=1)
    values = {"main_user.first_name": sup.first_name, "main_user.last_name": sup.last_name,
              "main_user.email": sup.email, "main_user.phone_number": sup.phone_number,
              "instruction": task.instruction, "app_descriptions": apps}
    return re.sub(r"\{\{\s*([\w.]+)\s*\}\}", lambda m: str(values.get(m.group(1), m.group(0))), template.lstrip())


def text_to_messages(text):
    """「USER:」「ASSISTANT:」で区切った指示文を、会話の形にする (公式と同じ)。"""
    messages, last = [], 0
    for m in re.finditer("(USER|ASSISTANT|SYSTEM):\n", text, flags=re.I):
        if messages:
            messages[-1]["content"] = text[last:m.start()]
        messages.append({"role": m.group(1).lower(), "content": None})
        last = m.end()
    messages[-1]["content"] = text[last:]
    return messages


def extract_code(text):
    """最初のコードの塊だけを使い、その後ろは捨てる (公式の ignore_multiple_calls と同じ)。"""
    m = re.search(FULL_CODE, text, flags=re.S)
    if m:
        return m.group(1).strip(), text[: m.end()]
    m = re.match(PARTIAL_CODE, text, flags=re.S)  # 閉じていない塊 (書ける長さの上限で切れたとき)
    if m:
        return m.group(1).strip(), text + ("" if text.endswith("\n") else "\n") + "```"
    return "", text


def chat(a, messages):
    """モデルを 1 回呼ぶ。--cache-dir があれば、同じ依頼 (会話、書ける上限、札) の返事は記録から返す (SPEC P19)。

    温度 0 で同じエンジンなら同じ依頼に同じ返事が返る (P15 で確かめた範囲) ので、腕が何かを変える往復までは
    モデルを回さずに進める。記録には用事の中身が入るので、--cache-dir はリポジトリの外に置く。
    """
    body = {"model": a.model, "messages": messages, "temperature": a.temperature, "seed": a.seed, "max_tokens": a.max_tokens}
    path = None
    if a.cache_dir:
        key = hashlib.sha256(json.dumps([a.cache_tag, body], sort_keys=True, ensure_ascii=False).encode()).hexdigest()
        path = os.path.join(a.cache_dir, key + ".json")
        if os.path.exists(path) and not a.cache_refresh:
            with open(path, encoding="utf-8") as f:
                out = json.load(f)["out"]
            out["replayed"] = True
            return out
    req = urllib.request.Request(a.base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json", "Authorization": "Bearer " + a.api_key})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    if path:
        os.makedirs(a.cache_dir, exist_ok=True)
        with open(path + ".tmp", "w", encoding="utf-8") as f:
            json.dump({"tag": a.cache_tag, "messages": messages, "max_tokens": a.max_tokens, "out": out}, f, ensure_ascii=False)
        os.replace(path + ".tmp", path)
    return out


def count_lines(path):
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for _ in f)


# H6 (SPEC 0.5、13.9): 終わったと申告する前に、終わりの条件を今の状態と照らして確かめさせる。
# API の呼び出しは道具の側に書き込まない。申告を含むコードを 1 回だけ実行せずに返し、確かめを頼むだけ。
GOAL_CHECK = (
    "The code block above was NOT executed, because it marks the task as complete. "
    "Before completing, check the task against its completion conditions:\n"
    "1. In one or two comment lines, restate exactly what the task asks for: what must be true in the apps, "
    "or what exact answer is expected (including its format).\n"
    "2. Verify it with read-only API calls and print the evidence. Do not change anything in this step.\n"
    "3. If something is missing or wrong, fix it. When everything is verified, call complete_task again.\n"
)


def run_task(tid, a, template, steps_file):
    now = lambda: os.times().elapsed  # AppWorld は中で時計を止めるので、time は使えない
    t0 = now()
    rec = dict(id=tid, finished=False, called_complete=False, stop="max_steps", steps=0, code_steps=0, api_calls=0,
               read_tokens=0, cached_tokens=0, written_tokens=0, read_ms=0.0, write_ms=0.0, exec_ms=0.0, goal_checks=0, failed_steps=0,
               replayed_steps=0, replayed_ms=0.0)
    with AppWorld(task_id=tid, experiment_name=a.experiment, random_seed=100, raise_on_extra_parameters=True) as world:
        messages = text_to_messages(render(template, world.task) + "\n\n")
        log = os.path.join(world.output_logs_directory, "api_calls.jsonl")
        for step in range(1, a.max_steps + 1):
            try:
                out = chat(a, messages)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:2000]
                # 文脈があふれたのは、モデルの台の故障ではなく、その腕の結果 (SPEC P17)。やり直さない。
                rec["stop"] = "context_overflow" if "context" in body.lower() else "model_error_%d" % e.code
                break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                rec["stop"] = "model_error_" + type(e).__name__
                break
            u, tm = out.get("usage") or {}, out.get("timings") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", tm.get("cache_n", 0)) or 0
            code, fixed = extract_code(out["choices"][0]["message"].get("content") or "")
            messages.append({"role": "assistant", "content": fixed + "\n\n"})
            calls_before, t1 = count_lines(log), now()
            if a.goal_check > rec["goal_checks"] and "complete_task(" in code:
                rec["goal_checks"] += 1
                output = GOAL_CHECK
            else:
                output = world.execute(code)
            calls = count_lines(log) - calls_before
            if a.tool_delay_ms and calls:  # 外のサービスを呼ぶ道具の遅さを足した条件 (計測台の種目 appworld の段)
                _REAL_SLEEP(calls * a.tool_delay_ms / 1000)
            exec_ms = (now() - t1) * 1000
            row = dict(id=tid, step=step, read_tokens=u.get("prompt_tokens", 0), cached_tokens=cached,
                       written_tokens=u.get("completion_tokens", 0), read_ms=round(tm.get("prompt_ms", 0)),
                       write_ms=round(tm.get("predicted_ms", 0)), exec_ms=round(exec_ms), api_calls=calls,
                       has_code=bool(code), output_chars=len(output),
                       failed=output.startswith("Execution failed"), replayed=bool(out.get("replayed")))
            if row["replayed"]:  # 記録から返した往復。時間は記録の値 (回していれば掛かった時間) を入れてある
                rec["replayed_steps"] += 1
                rec["replayed_ms"] += row["read_ms"] + row["write_ms"]
            if steps_file:
                steps_file.write(json.dumps(row) + "\n")
                steps_file.flush()
            rec["steps"] += 1
            rec["code_steps"] += bool(code)
            rec["api_calls"] += calls
            rec["failed_steps"] += row["failed"]  # 実行が例外で止まった往復 (W20 の決める数字)
            for k in ("read_tokens", "cached_tokens", "written_tokens", "read_ms", "write_ms", "exec_ms"):
                rec[k] += row[k]
            if world.task_completed():
                rec["stop"], rec["called_complete"] = "complete_task", True
                break
            if a.max_output_chars and len(output) > a.max_output_chars:
                output = output[: a.max_output_chars] + "\n[TRUNCATED]"
            messages.append({"role": "user", "content": "Output:\n```\n" + output + ("" if output.endswith("\n") else "\n") + "```\n\n"})
        ev = world.evaluate()
        rec["finished"] = bool(ev.success)
        rec["tests_passed"] = "%d/%d" % (ev.pass_count, ev.num_tests)
        world.save_logs()
    rec["seconds"] = round(now() - t0, 1)
    return rec


# 箱 C (runner 41): 先行手法 FullCodeReflexion (AppWorld 原典の「全部を 1 つのコードで書く」+ Reflexion)。
# 1 回の試行 = 新しい世界で、課題全体を 1 つのコードの塊で書かせて 1 回だけ実行する。終わらなければ (complete_task が呼ばれない、
# または例外) 実行結果の追跡文を見せて、新しい世界で全体を書き直させる (最大 --trials 回)。採点は最後の試行の世界の状態。
# 採点 (ground truth) は試行の判断に使わない。終わったかは complete_task が呼ばれたかだけで見る。
FCR_INSTRUCTION = (
    "\n\nIMPORTANT: In this setting you do NOT get a multi-step conversation. Write the COMPLETE Python program that solves the whole task "
    "in ONE ```python code block (look up API docs inside the program with print(...) if you need them, log in to the apps, do the work, "
    "and call apis.supervisor.complete_task(...) at the end). The program is executed once on a fresh state, and you see its output. "
    "If it fails or does not finish, you will be shown the output and asked to write the complete program again from scratch.\n"
)
FCR_RETRY = (
    "Output:\n```\n{out}\n```\n\nThe program above did not complete the task (complete_task was not called successfully). "
    "Reflect briefly in comment lines on what went wrong (read the output), then write the COMPLETE corrected program again "
    "in ONE ```python code block. It runs from a fresh state, so include every step again.\n"
)


def run_task_fcr(tid, a, template, steps_file):
    now = lambda: os.times().elapsed
    t0 = now()
    rec = dict(id=tid, finished=False, called_complete=False, stop="max_trials", steps=0, code_steps=0, api_calls=0,
               read_tokens=0, cached_tokens=0, written_tokens=0, read_ms=0.0, write_ms=0.0, exec_ms=0.0, goal_checks=0, failed_steps=0,
               replayed_steps=0, replayed_ms=0.0, trials=0)
    history = []  # (code, output) の組。直前の 2 件だけ会話に載せる (文脈が短い 4B のため)
    world = None
    try:
        for trial in range(1, a.trials + 1):
            if world is not None:
                world.close()
            world = AppWorld(task_id=tid, experiment_name=a.experiment, random_seed=100, raise_on_extra_parameters=True)
            if trial == 1:
                first = text_to_messages(render(template, world.task) + FCR_INSTRUCTION + "\n\n")
            messages = list(first)
            for code, output in history[-2:]:
                messages.append({"role": "assistant", "content": "```python\n" + code + "\n```\n\n"})
                messages.append({"role": "user", "content": FCR_RETRY.format(out=output)})
            log = os.path.join(world.output_logs_directory, "api_calls.jsonl")
            try:
                out = chat(a, messages)
            except urllib.error.HTTPError as e:
                body = e.read().decode("utf-8", "replace")[:2000]
                rec["stop"] = "context_overflow" if "context" in body.lower() else "model_error_%d" % e.code
                break
            except (urllib.error.URLError, TimeoutError, OSError) as e:
                rec["stop"] = "model_error_" + type(e).__name__
                break
            u, tm = out.get("usage") or {}, out.get("timings") or {}
            cached = (u.get("prompt_tokens_details") or {}).get("cached_tokens", tm.get("cache_n", 0)) or 0
            code, fixed = extract_code(out["choices"][0]["message"].get("content") or "")
            calls_before, t1 = count_lines(log), now()
            output = world.execute(code) if code else "No code block found."
            calls = count_lines(log) - calls_before
            exec_ms = (now() - t1) * 1000
            row = dict(id=tid, step=trial, read_tokens=u.get("prompt_tokens", 0), cached_tokens=cached,
                       written_tokens=u.get("completion_tokens", 0), read_ms=round(tm.get("prompt_ms", 0)),
                       write_ms=round(tm.get("predicted_ms", 0)), exec_ms=round(exec_ms), api_calls=calls,
                       has_code=bool(code), output_chars=len(output), failed=output.startswith("Execution failed"),
                       replayed=bool(out.get("replayed")))
            if row["replayed"]:
                rec["replayed_steps"] += 1
                rec["replayed_ms"] += row["read_ms"] + row["write_ms"]
            if steps_file:
                steps_file.write(json.dumps(row) + "\n")
                steps_file.flush()
            rec["steps"] += 1
            rec["trials"] += 1
            rec["code_steps"] += bool(code)
            rec["api_calls"] += calls
            rec["failed_steps"] += row["failed"]
            for k in ("read_tokens", "cached_tokens", "written_tokens", "read_ms", "write_ms", "exec_ms"):
                rec[k] += row[k]
            if world.task_completed() and not row["failed"]:
                rec["stop"], rec["called_complete"] = "complete_task", True
                break
            history.append((code, output[-a.fcr_trace_chars:] if len(output) > a.fcr_trace_chars else output))
        if world.task_completed():
            rec["called_complete"] = True
        ev = world.evaluate()
        rec["finished"] = bool(ev.success)
        rec["tests_passed"] = "%d/%d" % (ev.pass_count, ev.num_tests)
        world.save_logs()
    finally:
        if world is not None:
            world.close()
    rec["seconds"] = round(now() - t0, 1)
    return rec


def summary(rows):
    n = len(rows)
    med = lambda k: "%g" % st.median(r[k] for r in rows)
    tot = lambda k: sum(r[k] for r in rows)
    print("\n## まとめ (%d 件)\n" % n)
    print("- A 終わった (TGC): %d/%d (%.1f%%)" % (tot("finished"), n, 100 * tot("finished") / n))
    scen = {}
    for r in rows:
        scen.setdefault(r["id"].split("_")[0], []).append(r["finished"])
    full = [v for v in scen.values() if len(v) == 3]
    if full:
        print("- A 同じ用事の 3 つの変形がすべて終わった (SGC): %d/%d (%.1f%%)" % (sum(all(v) for v in full), len(full), 100 * sum(all(v) for v in full) / len(full)))
    print("- 終わったと自分で申告した: %d/%d、うち違っていた: %d" % (
        tot("called_complete"), n, sum(1 for r in rows if r["called_complete"] and not r["finished"])))
    if any(r.get("goal_checks") for r in rows):
        print("- 終わりの条件の確かめを頼んだ: %d 件" % sum(1 for r in rows if r.get("goal_checks")))
    print("- E モデルの往復 (中央値): %s 回、API 呼び出し: %s 回" % (med("steps"), med("api_calls")))
    if tot("code_steps"):
        print("- E 1 往復あたりの API 呼び出し (全体): %.2f 回" % (tot("api_calls") / tot("code_steps")))
    print("- E 読んだトークン (中央値): %s、うち使い回し: %s。書いたトークン: %s" % (med("read_tokens"), med("cached_tokens"), med("written_tokens")))
    if all("failed_steps" in r for r in rows) and tot("steps"):
        print("- E 実行が例外で止まった往復: %d/%d (%.1f%%)" % (tot("failed_steps"), tot("steps"), 100 * tot("failed_steps") / tot("steps")))
    print("- D 1 件の時間 (中央値): %s 秒" % med("seconds"))
    replayed = sum(r.get("replayed_ms", 0) for r in rows)
    if replayed:
        print("- 記録から返した往復: %d/%d。回さずに済んだ時間: %.0f 秒 (下の内訳と合計は、全部回したときの見当)" % (
            sum(r.get("replayed_steps", 0) for r in rows), tot("steps"), replayed / 1000))
    total = (tot("seconds") * 1000 + replayed) or 1
    print("- D 時間の内訳 (全体): 読む %.0f%%、書く %.0f%%、道具の実行 %.0f%%、その他 %.0f%%" % (
        100 * tot("read_ms") / total, 100 * tot("write_ms") / total, 100 * tot("exec_ms") / total,
        100 * (total - tot("read_ms") - tot("write_ms") - tot("exec_ms")) / total))
    print("- 止まった理由: %s" % dict((s, sum(1 for r in rows if r["stop"] == s)) for s in sorted({r["stop"] for r in rows})))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base-url", help="OpenAI 互換の口。--summarize だけなら要らない")
    p.add_argument("--model", default="local")
    p.add_argument("--api-key", default=os.environ.get("OPENAI_API_KEY", "none"))
    p.add_argument("--split", default="dev", help="train、dev、test_normal、test_challenge")
    p.add_argument("--limit", type=int, help="先頭から何件か。3 件で 1 つの用事 (変形が 3 つ)")
    p.add_argument("--every", type=int, default=1, help="3 なら、用事ごとに 1 つ目の変形だけ")
    p.add_argument("--ids", nargs="*")
    p.add_argument("--prompt-file", help="公式の指示文 (react_code_agent/instructions.txt)。なければ短い指示")
    p.add_argument("--max-steps", type=int, default=50, help="公式の設定は 50")
    p.add_argument("--max-tokens", type=int, default=1024, help="1 往復で書ける上限")
    p.add_argument("--max-output-chars", type=int, default=0, help="道具の出力を切る長さ。0 は切らない (公式と同じ)")
    p.add_argument("--tool-delay-ms", type=float, default=0, help="API 呼び出し 1 回ごとに足す待ち時間 (外のサービスの遅さを模す)。0 は足さない")
    p.add_argument("--goal-check", type=int, default=0, help="終わったと申告する前に、終わりの条件の確かめを頼む回数 (H6)。0 は頼まない (公式と同じ)")
    p.add_argument("--mode", default="react", choices=["react", "fullcodereflexion"], help="react は公式の ReAct。fullcodereflexion は箱 C (先行手法)")
    p.add_argument("--trials", type=int, default=4, help="fullcodereflexion の試行の上限")
    p.add_argument("--fcr-trace-chars", type=int, default=2500, help="書き直しのとき見せる追跡文の長さ (末尾)")
    p.add_argument("--cache-dir", help="同じ依頼の返事を記録から返す置き場 (SPEC P19)。用事の中身が入るので、リポジトリの外に置く")
    p.add_argument("--cache-tag", default="", help="記録を分ける札 (モデル、量子化、エンジンの版、文脈の幅)。違う設定の記録を混ぜない")
    p.add_argument("--cache-refresh", action="store_true", help="記録があっても回し直して、上書きする")
    p.add_argument("--experiment", default="yardstick")
    p.add_argument("--temperature", type=float, default=0, help="0 が公式と同じ。種を変えて N 本流す (pass@N) ときだけ上げる")
    p.add_argument("--seed", type=int, default=100, help="モデルの種。--temperature が 0 なら効かない")
    p.add_argument("--out", default="appworld_run.jsonl")
    p.add_argument("--steps-out", help="往復ごとの記録 (数字だけ) を書く先")
    p.add_argument("--resume", action="store_true", help="--out にある用事は飛ばして、続きから")
    p.add_argument("--summarize", action="store_true", help="--out を読んで、まとめだけ出す")
    a = p.parse_args()

    rows = []
    if (a.resume or a.summarize) and os.path.exists(a.out):
        with open(a.out) as f:
            rows = [json.loads(line) for line in f if line.strip()]
    if not a.summarize:
        template = open(a.prompt_file, encoding="utf-8").read() if a.prompt_file else SHORT_PROMPT
        ids = a.ids or load_task_ids(a.split)[:: a.every][: a.limit]
        done = {r["id"] for r in rows}
        steps_file = open(a.steps_out, "a") if a.steps_out else None
        with open(a.out, "a" if a.resume else "w") as f:
            for tid in ids:
                if tid in done:
                    continue
                rec = (run_task_fcr if a.mode == "fullcodereflexion" else run_task)(tid, a, template, steps_file)
                rows.append(rec)
                f.write(json.dumps(rec) + "\n")
                f.flush()
                print(json.dumps(rec), flush=True)
    if rows:
        summary(rows)


if __name__ == "__main__":
    main()
