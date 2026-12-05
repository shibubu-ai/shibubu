"""W5 (d) 自分で練習してためる (SPEC 12.11)。評価する用事は一度も見ない。

  gen   API の一覧 (api_docs の説明) だけから、同じモデルに易しい練習の課題を書かせる (アプリごとに数件)。
        世界 (データ) は train の用事のものを借りる。依頼文は使わない。
  gate  練習の記録 (overlap_run.py --practice --dump) から、門を通った用事を選ぶ。門は採点を使わない:
        終わったと申告した、失敗の申告 (status="fail") ではない、最後の往復がエラーでない、
        手元以外のアプリの API を 1 回以上エラーなく呼んだ。

出力の練習の課題は、モデルが書いた文なのでリポジトリの外に置く。
"""
import argparse
import json
import re
import urllib.request

from appworld import AppWorld, load_task_ids

APPS = ["spotify", "gmail", "amazon", "venmo", "phone", "simple_note", "todoist", "splitwise", "file_system"]

ASK = """Here are the APIs of the {app} app:
{apis}

Write {n} simple tasks that I (the user of this phone) could ask an assistant to do in the {app} app.
Each task must need only 1 or 2 of these APIs after logging in, and should only read information (do not send, buy, delete or change anything).
Each task must have a short, checkable answer (a name, a number, or a title). Do not use specific names or values that you do not know; refer to things like "my most recent", "how many", "the first".
Write one task per line, starting with "- ". No other text."""


def chat(base_url, content, max_tokens=400):
    body = {"model": "local", "temperature": 0, "seed": 100, "max_tokens": max_tokens,
            "messages": [{"role": "user", "content": content}]}
    req = urllib.request.Request(base_url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())["choices"][0]["message"]["content"] or ""


def gen(a):
    world_ids = load_task_ids("train")
    out = []
    with AppWorld(task_id=world_ids[0], experiment_name="practice_gen") as w:
        for app in APPS:
            apis = w.apis.api_docs.show_api_descriptions(app_name=app)
            lines = "\n".join("- %s: %s" % (x["name"], x["description"]) for x in apis)
            text = chat(a.base_url, ASK.format(app=app, apis=lines, n=a.per_app))
            tasks = [re.sub(r"^\s*[-*\d.]+\s*", "", t).strip() for t in text.splitlines() if t.strip().startswith(("-", "*"))]
            for k, t in enumerate(tasks[: a.per_app]):
                # 世界は train の用事を順に借りる (評価する dev / test の世界は使わない)
                out.append(dict(id="p_%s_%d" % (app, k), app=app, world=world_ids[(len(out) * 3) % len(world_ids)], instruction=t))
            print(app, len(tasks))
    with open(a.out, "w") as f:
        for r in out:
            f.write(json.dumps(r) + "\n")


def gate(a):
    runs = {r["id"]: r for p in a.runs for r in map(json.loads, open(p))}
    dumps = {}
    for p in a.dump:
        for r in map(json.loads, open(p)):
            dumps.setdefault(r["id"], []).append(r)
    passed = []
    for pid, rec in runs.items():
        rows = sorted(dumps.get(pid, []), key=lambda r: r["step"])
        if not rec.get("called_complete") or not rows:
            continue
        last = rows[-1]
        if last["output"].startswith("Execution failed") or re.search(r"status\s*=\s*['\"]fail", last["code"]):
            continue
        ok_remote = any(re.search(r"apis\.(?!supervisor|api_docs)\w+\.", r["code"]) and not r["output"].startswith("Execution failed") for r in rows)
        if ok_remote:
            passed.append(pid)
    print("practice tasks %d, called complete %d, passed gate %d" % (
        len(runs), sum(1 for r in runs.values() if r.get("called_complete")), len(passed)))
    with open(a.out, "w") as f:
        for p in passed:
            f.write(p + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["gen", "gate"])
    p.add_argument("--base-url", default="http://127.0.0.1:8099/v1")
    p.add_argument("--per-app", type=int, default=3)
    p.add_argument("--runs", nargs="*", default=[])
    p.add_argument("--dump", nargs="*", default=[])
    p.add_argument("--out", required=True)
    a = p.parse_args()
    gen(a) if a.cmd == "gen" else gate(a)


if __name__ == "__main__":
    main()
