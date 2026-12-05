"""H11 (SPEC 12.10): 終わりは OS が状態で確かめる。モデルを回し直さず、記録に門 (腕 2) と確かめ役 (腕 3) を当てる。

手順:
  1. 「終わったと申告した」用事ごとに、エージェントが書いたコードを AppWorld の中で流し直し (乱数の種と時計は固定)、
     API の呼び出しごとに、アプリ・API・HTTP の種類・引数・成否・戻り値を取る。
  2. 正しい申告の例として、同じ用事のお手本の解 (train と dev だけ) を同じように流す。
  3. 腕 2 の門 (モデルを呼ばない) と、腕 3 の確かめ役 (用事の文と、状態を変えた呼び出しと戻り値だけを渡す) を当て、
     当たり (違っていた申告を差し戻せた割合) と空振り (正しい申告を差し戻した割合) を数える。

状態を変えるかどうかは、道具の定義の HTTP の種類 (GET 以外) で機械的に決める。名前の決め打ちはしない。
確かめ役は API を呼ばない。記録には用事の文面も解も入れない (番号と数字だけ)。

  python3 h11_gate.py --claims <AppWorld の outputs/<experiment>/tasks> ... --oracle-ids <id> ... --out h11.jsonl [--verifier-url URL]
"""
import argparse
import json
import os
import re
import sys
import urllib.request

from appworld import AppWorld
from appworld.requester import _get_api_name_to_doc

LIST_LIMIT = "page_limit"
FULL = False  # True にすると戻り値を丸ごと残す (h12_15.py が使う)


def doc(app, api):
    try:
        return _get_api_name_to_doc(app, include_private_apis=True)[api]
    except Exception:
        return None


def code_blocks(env_io_md):
    text = open(env_io_md).read()
    parts = re.split(r"### Environment Interaction \d+", text)[1:]
    out = []
    for p in parts:
        m = re.search(r"```python\n(.*?)\n```", p, flags=re.S)
        if m:
            out.append(m.group(1))
    return out


def replay(tid, code, experiment):
    """コードを流し直し、呼び出しの列を返す。"""
    calls = []
    with AppWorld(task_id=tid, experiment_name=experiment, random_seed=100, raise_on_extra_parameters=True,
                  load_ground_truth=True, ground_truth_mode="full") as world:
        real = recorder(world, calls)
        for c in code:
            world.execute(c)
        world.requester.request = real
        completed = world.task_completed()
        ev = world.evaluate()
        instruction = world.task.instruction
        apps = list(world.task.allowed_apps)
    return calls, completed, bool(ev.success), instruction, apps


def answer_of(calls):
    for c in reversed(calls):
        if c["method"] != "GET" and "answer" in c["data"]:
            return c["data"].get("answer")
    return None


def gate(calls, details=None):
    """腕 2 の門。引っかかった理由の一覧を返す (空なら通す)。details にリストを渡すと、モデルに返す事実の文を足す。"""
    body = [c for c in calls if c["app"] != "api_docs"]
    # 最後の呼び出しは終わりの申告そのもの (完了した用事なので必ずある)。状態を変えた仕事には数えない
    work = body[:-1] if body and body[-1]["method"] != "GET" else body
    reasons = []
    changed = [c for c in work if c["method"] != "GET" and c["ok"]]
    if not changed and answer_of(calls) in (None, ""):
        reasons.append("no_change_no_answer")
        if details is not None:
            details.append("No state-changing API call succeeded, and no answer is given.")
    groups = {}
    for c in work:
        if c.get("paged") and c["ok"]:
            key = (c["app"], c["api"], json.dumps({k: v for k, v in c["data"].items() if k != "page_index"}, sort_keys=True, default=str))
            pi = c["data"].get("page_index", 0)
            if key not in groups or pi >= groups[key]["data"].get("page_index", 0):
                groups[key] = c
    for c in groups.values():
        if c.get("n") is not None and c.get("limit") and c["n"] >= c["limit"]:
            # 先頭の 1 ページだけを見た呼び出し (検索の上位を取る使い方) と、めくり始めて途中でやめた呼び出しを分ける
            pi = c["data"].get("page_index", 0)
            reasons.append("unfinished_pages" if pi > 0 else "first_page_only")
            if details is not None:
                details.append("apis.%s.%s returned a full page (%d items, page_limit %s) at page_index=%d, and later pages "
                               "were not read." % (c["app"], c["api"], c["n"], c["limit"], pi))
    if work and not work[-1]["ok"]:
        reasons.append("last_call_failed")
        if details is not None:
            details.append("The last API call (apis.%s.%s) failed: %s" % (work[-1]["app"], work[-1]["api"], work[-1]["resp"][:150]))
    return reasons


def recorder(world, calls):
    """world.requester.request を包んで、呼び出しごとに成否と戻り値の大きさを記録する。API は足さない。"""
    real = world.requester.request

    def request(_app_name, _api_name, *args, **kw):
        d = doc(_app_name, _api_name)
        rec = dict(app=_app_name, api=_api_name, method=(d or {}).get("method", "?").upper(),
                   data={k: v for k, v in kw.items() if k != "access_token"})
        if d:
            rec["paged"] = any(p["name"] == "page_index" for p in d["parameters"])
            rec["limit"] = kw.get(LIST_LIMIT, next((p.get("default") for p in d["parameters"] if p["name"] == LIST_LIMIT), None))
        try:
            r = real(_app_name, _api_name, *args, **kw)
            rec.update(ok=True, n=len(r) if isinstance(r, list) else None, resp=json.dumps(r, default=str)[:300], full=r if FULL else None)
            calls.append(rec)
            return r
        except Exception as e:
            rec.update(ok=False, resp=str(e)[:300])
            calls.append(rec)
            raise
    world.requester.request = request
    return real

PREDICATE = ("Before doing a task, write its completion predicate: the exact set of changes that must exist in the apps "
             "when the task is done, and nothing else. Use JSON only, in this form:\n"
             '{{"changes": [{{"op": "add|delete|update", "app": "<app name>", "fields": {{"<field>": "<value from the task>"}}}}], '
             '"needs_answer": true|false}}\n'
             "One entry per change (repeat entries if several items change). Use fields only for values stated in the task. "
             "If the task only asks for information, changes is empty and needs_answer is true.\n"
             "Apps: {apps}\nTask: {instruction}\n")
OP = {"POST": "add", "DELETE": "delete", "PUT": "update", "PATCH": "update"}


def write_predicate(url, instruction, apps):
    msg = [{"role": "user", "content": PREDICATE.format(apps=", ".join(apps), instruction=instruction)}]
    body = {"messages": msg, "temperature": 0, "seed": 100, "max_tokens": 300, "id_slot": 2, "cache_prompt": False}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    text = out["choices"][0]["message"].get("content") or ""
    m = re.search(r"\{.*\}", text, flags=re.S)
    try:
        return json.loads(m.group(0)) if m else None
    except Exception:
        return None


def norm(v):
    return str(v).strip().lower()


def credential_call(c):
    """資格の受け渡し (ログインなど) は副作用に数えない。名前ではなく、定義の引数に password があるかで決める。"""
    d = doc(c["app"], c["api"])
    return bool(d) and any(p["name"] == "password" for p in d["parameters"])


def apply_predicate(pred, calls):
    """腕 6: 述語を、状態を変えた呼び出しの記録に決まった手順で当てる。モデルには聞かない。"""
    if not pred or not isinstance(pred.get("changes"), list):
        return ["no_predicate"]
    body = [c for c in calls if c["app"] != "api_docs"]
    work = body[:-1] if body and body[-1]["method"] != "GET" else body
    changed = [c for c in work if c["method"] != "GET" and c["ok"] and not credential_call(c)]
    used, reasons = set(), []
    for ch in pred["changes"]:
        if not isinstance(ch, dict):
            continue
        hit = None
        for i, c in enumerate(changed):
            if i in used or OP.get(c["method"]) != ch.get("op") or norm(c["app"]) != norm(ch.get("app", "")):
                continue
            vals = [norm(v) for v in c["data"].values()]
            f = ch.get("fields") or {}
            if all(norm(c["data"].get(k, "")) == norm(v) or any(norm(v) in x for x in vals) for k, v in f.items()):
                hit = i
                break
        if hit is None:
            reasons.append("missing_change")
        else:
            used.add(hit)
    if len(used) < len(changed):
        reasons.append("side_effect")
    if pred.get("needs_answer") and answer_of(calls) in (None, ""):
        reasons.append("no_answer")
    return reasons


VERIFY = ("You check whether a task was completed, using only the task and the state-changing API calls that were made "
          "(with their results), plus the final answer if any. You cannot call APIs.\n\nTask: {instruction}\n\n"
          "State-changing calls (in order):\n{calls}\n\nFinal answer given: {answer}\n\n"
          "Was the task fully completed? Reply with exactly one line starting with YES or NO, then a short reason.")


def verify(url, instruction, calls):
    changed = [c for c in calls if c["method"] != "GET" and c["app"] not in ("api_docs",)]
    lines = "\n".join("- %s.%s(%s) -> %s%s" % (c["app"], c["api"], json.dumps(c["data"], default=str)[:200],
                                               "" if c["ok"] else "FAILED: ", c["resp"][:200]) for c in changed) or "(none)"
    msg = [{"role": "user", "content": VERIFY.format(instruction=instruction, calls=lines, answer=answer_of(calls))}]
    body = {"messages": msg, "temperature": 0, "seed": 100, "max_tokens": 60, "id_slot": 2, "cache_prompt": False}
    req = urllib.request.Request(url.rstrip("/") + "/chat/completions", data=json.dumps(body).encode(),
                                 headers={"Content-Type": "application/json"})
    out = json.loads(urllib.request.urlopen(req, timeout=3600).read())
    text = (out["choices"][0]["message"].get("content") or "").strip()
    return text.upper().startswith("YES"), (out.get("usage") or {}).get("prompt_tokens", 0)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--claims", nargs="*", default=[], help="AppWorld の outputs/<experiment>/tasks の場所")
    p.add_argument("--oracle-ids", nargs="*", default=[])
    p.add_argument("--verifier-url")
    p.add_argument("--out", default="h11.jsonl")
    a = p.parse_args()
    rows = []
    items = []
    for d in a.claims:
        for tid in sorted(os.listdir(d)):
            md = os.path.join(d, tid, "logs", "environment_io.md")
            if os.path.exists(md):
                items.append(("agent:" + os.path.basename(os.path.dirname(d.rstrip("/"))), tid, code_blocks(md)))
    for tid in a.oracle_ids:
        from appworld.task import Task
        t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
        items.append(("oracle", tid, [t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)"]))
    for src, tid, code in items:
        if tid.split("_")[0] and src.startswith("agent") and not any("complete_task(" in c for c in code):
            continue  # 申告していない用事は対象外
        if any(".supervisor.complete_task(" in c and "fail" in c.split("complete_task(")[-1][:40] for c in code):
            continue  # できないと申告した用事も対象外
        calls, completed, success, instruction, apps = replay(tid, code, "h11_replay")
        if not completed:
            continue
        g = gate(calls)
        row = dict(src=src, id=tid, success=success, gate=g, n_calls=len(calls),
                   n_changed=sum(1 for c in calls if c["method"] != "GET" and c["app"] != "api_docs"))
        if a.verifier_url:
            ok, ntok = verify(a.verifier_url, instruction, calls)
            row["verifier_yes"], row["verifier_tokens"] = ok, ntok
            pred = write_predicate(a.verifier_url, instruction, apps)
            row["pred_reasons"] = apply_predicate(pred, calls)
            row["pred_changes"] = len(pred["changes"]) if pred and isinstance(pred.get("changes"), list) else None
        rows.append(row)
        print(json.dumps(row), flush=True)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    wrong = [r for r in rows if not r["success"]]
    right = [r for r in rows if r["success"]]
    print("\n申告 %d 件 (違っていた %d、正しい %d)" % (len(rows), len(wrong), len(right)))
    for name, rule in (("腕 2 門 (先頭ページだけも引っかける)", lambda r: bool(r["gate"])),
                       ("腕 2 門 (先頭ページだけは通す)", lambda r: bool(set(r["gate"]) - {"first_page_only"}))):
        print("%s: 当たり %d/%d、空振り %d/%d" % (name, sum(rule(r) for r in wrong), len(wrong),
                                             sum(rule(r) for r in right), len(right)))
    for k in ("no_change_no_answer", "unfinished_pages", "first_page_only", "last_call_failed"):
        print("  理由 %s: 違っていた申告 %d、正しい申告 %d" % (k, sum(k in r["gate"] for r in wrong), sum(k in r["gate"] for r in right)))
    if a.verifier_url:
        for name, rule in (("腕 3 門と確かめ役", lambda r: bool(set(r["gate"]) - {"first_page_only"}) or not r["verifier_yes"]),
                           ("確かめ役だけ", lambda r: not r["verifier_yes"]),
                           ("腕 6 述語を先に書く", lambda r: bool(r["pred_reasons"]))):
            print("%s: 当たり %d/%d、空振り %d/%d" % (name, sum(rule(r) for r in wrong), len(wrong),
                                                 sum(rule(r) for r in right), len(right)))


if __name__ == "__main__":
    main()
