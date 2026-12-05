"""pager_h23m の読み (答えが要る用事か) の正否だけを数える。往復は回さない (spec 2、2026-12-01 23:21Z)。
  python3 bench/h23m_read_check.py <AppWorld の data のある場所> <llama-server の URL> <out.json> id...
各用事の依頼文を 4B に 1 回だけ聞き (pager_h23m と同じ質問、温度 0)、お手本の答えが空かどうかとの一致を数える。
機械の規則 (kind_v2) との一致も同じ数え方で出す。出力は id と読み・正解・規則の読みだけ (依頼文は書かない)。"""
import json, os, sys, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "variants"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments", "h23"))
import pager_h23m
QUESTION = pager_h23m.QUESTION_V2 if os.environ.get("H23M_Q") == "v2" else pager_h23m.QUESTION
from answer_kind import kind_v2

root, url, out, ids = sys.argv[1], sys.argv[2], sys.argv[3], sys.argv[4:]
rows = []
for i in ids:
    task = json.load(open(os.path.join(root, "data/tasks", i, "specs.json")))["instruction"]
    ans = json.load(open(os.path.join(root, "data/tasks", i, "ground_truth/answer.json")))
    truth = "answer" if ans not in (None, "", []) else "action"
    body = {"messages": [{"role": "user", "content": QUESTION.format(task=task)}], "max_tokens": 4, "temperature": 0,
            "chat_template_kwargs": {"enable_thinking": False}}
    r = json.loads(urllib.request.urlopen(urllib.request.Request(url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                                                 headers={"Content-Type": "application/json"}), timeout=600).read())
    said = (r["choices"][0]["message"].get("content") or "").strip().lower()
    kind = "answer" if said.startswith("yes") else "action" if said.startswith("no") else "answer"
    rows.append({"id": i, "said": said, "model": kind, "truth": truth, "rule": kind_v2(task)})
json.dump(rows, open(out, "w"), indent=1)
n = len(rows)
print("model match %d/%d, rule match %d/%d" % (sum(r["model"] == r["truth"] for r in rows), n, sum(r["rule"] == r["truth"] for r in rows), n))
print("model wrong:", [(r["id"], r["truth"], r["said"]) for r in rows if r["model"] != r["truth"]])
print("rule wrong:", [(r["id"], r["truth"], r["rule"]) for r in rows if r["rule"] != r["truth"]])
print("model wrong and would erase a needed answer:", sum(r["model"] == "action" and r["truth"] == "answer" for r in rows))
