"""W5: 終わった用事の記録 (overlap_run.py --dump) から、OS が持つ手順を作る。

2 つの形を作る。
  a (根本的でない形): うまく動いた (エラーにならなかった) コードの塊を、用事ごとにそのまま並べる。次の用事では
    これを指示文に見せ、写すかどうかはモデルが決める。書く量は減らない見込みで、探す往復が減るかを見る。
  b (根本的な形): 同じモデルに、うまく動いたコードを「値を引数にした関数」に書き直させる。OS は関数を持ち、
    次の用事では REPL に先に定義して、指示文には呼び方と一行の説明だけを見せる。モデルは名前で呼ぶ。

決まり: 手順をためるのは train と dev の用事だけ (--split-check で test の id が混ざったら止める)。
人は API の呼び出しを書き込まない。関数の中身はモデルが書いたものだけ。
"""
import argparse
import ast
import json
import re
import urllib.request

from appworld import load_task_ids

ASK = """Below is Python code that ran without errors while you were doing a task with the AppWorld APIs (apis.<app>.<api>(...)).
Rewrite the reusable parts as Python functions that a later, different task could call.
Rules:
- Take task-specific values (names, emails, passwords, ids, dates, search words) as parameters. Do not hard-code them.
- Use the global `apis` object inside the functions. Return values instead of printing them.
- Go through all pages when an API is paginated (page_index).
- Give each function a one-line docstring saying what it returns.
- Do not call apis.supervisor.complete_task.
After the definitions, add one test call per function that uses the concrete values from the code below, like
# test
result_1 = function_name(...)
Reply with one ```python code block.

Code:
```python
{code}
```
"""


def ask_model(base_url, code, max_tokens):
    body = {"model": "local", "temperature": 0, "seed": 100, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": ASK.format(code=code)}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    return out["choices"][0]["message"]["content"] or "", out.get("usage", {})


def functions_from(text):
    m = re.search(r"```python\n(.*?)```", text, flags=re.S) or re.search(r"```python\n(.*)", text, flags=re.S)
    src = m.group(1) if m else text
    try:
        mod = ast.parse(src)
    except SyntaxError:
        return []
    out = []
    for n in mod.body:
        if not isinstance(n, ast.FunctionDef):
            continue
        seg = ast.get_source_segment(src, n)
        if "complete_task" in seg:
            continue
        args = ast.unparse(n.args)
        doc = (ast.get_docstring(n) or "").strip().split("\n")[0]
        out.append(dict(name=n.name, signature="%s(%s)" % (n.name, args), doc=doc, code=seg))
    return out


def verify(tid, text, fns):
    """実行で確かめる: 元の用事のまっさらな世界で関数を定義し、モデルが書いた試しの呼び出しを 1 つずつ動かす。
    エラーにならず、None や空でない値を返した関数だけを残す。"""
    from appworld import AppWorld
    m = re.search(r"```python\n(.*?)```", text, flags=re.S) or re.search(r"```python\n(.*)", text, flags=re.S)
    src = m.group(1) if m else text
    try:
        mod = ast.parse(src)
    except SyntaxError:
        return []
    tests = [ast.get_source_segment(src, n) for n in mod.body if not isinstance(n, (ast.FunctionDef, ast.Import, ast.ImportFrom))]
    ok = []
    with AppWorld(task_id=tid, experiment_name="induce_verify", random_seed=100) as w:
        w.execute("\n\n".join(f["code"] for f in fns))
        for f in fns:
            calls = [t for t in tests if re.search(r"\b%s\(" % re.escape(f["name"]), t)]
            if not calls:
                continue
            out = w.execute(calls[0] + "\nprint(repr(%s)[:200])" % _target(calls[0]))
            if not out.startswith("Execution failed") and out.strip() not in ("None", "[]", "{}", "''", "0"):
                ok.append(f)
    return ok


def _target(stmt):
    m = re.match(r"\s*(\w+)\s*=", stmt)
    return m.group(1) if m else "None"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--dump", nargs="+", required=True)
    p.add_argument("--base-url")
    p.add_argument("--out-a", required=True)
    p.add_argument("--out-b")
    p.add_argument("--max-tokens", type=int, default=1500)
    p.add_argument("--keep-complete", action="store_true", help="U: complete_task の塊も残す (解いたコードを丸ごと)")
    p.add_argument("--runs", nargs="*", default=[], help="overlap_run.py の --out (gate に使う)")
    p.add_argument("--gate", default="none", choices=["none", "self", "oracle", "door"],
                   help="none: エラーにならなかった塊は全部ためる。self: モデルが終わったと申告した用事だけ。"
                        "oracle: AppWorld の採点で終わった用事だけ (dev の採点を使う上限。現実の OS には無い)")
    a = p.parse_args()
    allowed = set(load_task_ids("train")) | set(load_task_ids("dev"))
    by_task = {}
    for path in a.dump:
        for line in open(path):
            r = json.loads(line)
            if r["id"] not in allowed:
                raise SystemExit("train と dev 以外の用事が混ざっている: " + r["id"])
            by_task.setdefault(r["id"], []).append(r)
    runs = {}
    for path in a.runs:
        for line in open(path):
            r = json.loads(line)
            runs[r["id"]] = r
    lib_a, lib_b, seen = [], [], set()
    for tid, rows in by_task.items():
        if a.gate == "self" and not runs.get(tid, {}).get("called_complete"):
            continue
        if a.gate == "door":  # OS の門 (採点は使わない): 終わったと申告、失敗の申告でない、最後の往復がエラーでない
            last = sorted(rows, key=lambda r: r["step"])[-1]
            if (not runs.get(tid, {}).get("called_complete") or last["output"].startswith("Execution failed")
                    or re.search(r"status\s*=\s*['\"]fail", last["code"])):
                continue
        if a.gate == "oracle" and not runs.get(tid, {}).get("finished"):
            continue
        rows.sort(key=lambda r: r["step"])
        good = [r["code"] for r in rows if r["code"] and "apis." in r["code"]
                and not r["output"].startswith("Execution failed") and (a.keep_complete or "complete_task" not in r["code"])]
        if not good:
            continue
        code = "\n\n".join(good)
        lib_a.append(dict(task=tid, code=code, blocks=len(good)))
        if a.out_b:
            text, usage = ask_model(a.base_url, code, a.max_tokens)
            fns = functions_from(text)
            n_written = len(fns)
            fns = verify(tid, text, fns) if fns else []
            for f in fns:
                name = f["name"]
                k = 2
                while f["name"] in seen:  # 名前がぶつかったら番号を付ける
                    f["name"] = "%s_%d" % (name, k)
                    k += 1
                if f["name"] != name:
                    f["code"] = f["code"].replace("def %s(" % name, "def %s(" % f["name"], 1)
                    f["signature"] = f["signature"].replace(name + "(", f["name"] + "(", 1)
                seen.add(f["name"])
                f["task"] = tid
                lib_b.append(f)
            print(tid, "blocks", len(good), "written", n_written, "verified", [f["name"] for f in fns], "tokens", usage.get("completion_tokens"))
    with open(a.out_a, "w") as f:
        for r in lib_a:
            f.write(json.dumps(r) + "\n")
    if a.out_b:
        with open(a.out_b, "w") as f:
            for r in lib_b:
                f.write(json.dumps(r) + "\n")
    print("a:", len(lib_a), "tasks; b:", len(lib_b), "functions")


if __name__ == "__main__":
    main()
