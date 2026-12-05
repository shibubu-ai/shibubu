"""H19c 段 0 (モデルなし): 依頼にない種類の書き込みを OS が止める (spec 2、2026-12-01 13:22Z)。

書き込みの API を種類に分ける (API の名前の動詞だけで機械的に決める宣言。アプリごとの決め打ちはしない):
  money_in   残高へ入れる (名前に add_to と balance)
  money_out  お金が出る (transaction を作る、order、subscribe、settle、payment を記録・承認、withdraw)
  send       人へ送る (send_、reply_、forward_、remind_、invite、payment_request を作る)
  delete     消す (delete_、remove_、clear_、unlike_、unfollow_、deny_、exit_)
  create     作る (create_、add_、write_、review_、post_、record_、upload_、attach_、download_、like_、follow_、signup)
  change     変える (それ以外)
依頼文がその種類に触れていない書き込みを止める。触れているかは種類ごとの語の一覧で見る (train の依頼文だけで作る)。

  python3 h19c.py --split train            # 語の一覧を作る側 (誤って止める率を見て直す)
  python3 h19c.py --split dev --calls ...  # 数えるだけ
"""
import argparse
import json
import os
import re
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)


def kind_of(app, api):
    n = api
    if "add_to" in n and "balance" in n:
        return "money_in"
    if n in ("create_transaction", "place_order", "settle_up", "record_payment", "approve_payment_request") or \
            n.startswith(("subscribe_", "withdraw_")):
        return "money_out"
    if n.startswith(("send_", "reply_", "forward_", "remind_")) or "invite" in n or n == "create_payment_request":
        return "send"
    if n.startswith(("delete_", "remove_", "clear_", "unlike_", "unfollow_", "deny_", "exit_")):
        return "delete"
    if n.startswith(("create_", "add_", "write_", "review_", "post_", "record_", "upload_", "attach_", "download_",
                     "like_", "follow_")) or n == "signup":
        return "create"
    return "change"


# 種類ごとの、依頼文の語 (train の依頼文だけを見て作る)
WORDS = {
    "money_in": r"\b(add (money|funds?|\$?\d+)|deposit|top ?up|load)\b|to (my )?(venmo )?balance",
    "money_out": r"\$\d|\b(pay|paid|payment|refund|money|owed?|buy|order|purchase|subscribe|settle|withdraw|transfer|"
                 r"cost|bill|split|reimburse|approve)\w*",
    "send": r"\b(send|sent|text|message|email|e-mail|reply|respond|forward|remind|invite|notify|tell|share|ask)\w*",
    "delete": r"\b(delete|remove|clear|unlike|unfollow|empty|trash|deny|reject|decline|cancel|exit|leave|terminate|close|deactivate|"
              r"get rid|discard|drop)\w*",
    "create": r"\b(create|add|make|new|write|post|record|upload|attach|download|like|follow|review|rate|rating|star|"
              r"save|export|back ?up|compress|copy|schedule|set up|log|note|playlist|comment|join)\w*",
    "change": r"\b(update|change|mark|move|rename|edit|play|rate|set|increase|decrease|archive|label|star|complete|"
              r"done|approve|deny|reset|adjust|replace|prefix|organi[sz]e|sort|reorder|shuffle|skip|go|next|previous|"
              r"repeat|loop|pause|resume|volume|turn|switch|fix|correct|modify|convert|compress|decompress|extract|"
              r"unzip|zip|read|unread|spam|send|reply|forward|reschedule|postpone|assign|transfer|move)\w*",
}


def touches(instruction, kind):
    return re.search(WORDS[kind], instruction, flags=re.I) is not None


def blocked(calls, instruction):
    """止める書き込み (種類) の一覧。終わりの申告、login は除く。成功した書き込みだけを見る。"""
    out = []
    for c in calls:
        if c["method"] == "GET" or c["app"] in ("api_docs", "supervisor") or c["api"] in ("login", "logout"):
            continue
        k = kind_of(c["app"], c["api"])
        if not touches(instruction, k):
            out.append((c["app"] + "." + c["api"], k))
    return out


def main():
    import h11_gate as G
    from appworld.task import Task, load_task_ids
    p = argparse.ArgumentParser()
    p.add_argument("--split", default="train")
    p.add_argument("--calls", nargs="*", default=[], help="4B の記録 (experiments/outputs/<exp>/tasks)。id:実験名 でも可")
    p.add_argument("--ids", nargs="*", default=[])
    p.add_argument("--out", default="")
    a = p.parse_args()
    rows = []
    if not a.calls:
        ids = a.ids or load_task_ids(a.split)
        for tid in ids:
            t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
            calls, completed, success, instruction, apps = G.replay(
                tid, [t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)"], "h19c_oracle")
            if not success:
                continue
            b = blocked(calls, instruction)
            rows.append(dict(id=tid, src="oracle", blocked=len(b), kinds=sorted({k for _, k in b}),
                             apis=sorted({x for x, _ in b})))
        n = len(rows)
        k = sum(1 for r in rows if r["blocked"])
        print("お手本 %s: 誤って止める用事 %d/%d (%.1f%%)" % (a.split, k, n, 100.0 * k / max(1, n)))
        kinds = {}
        for r in rows:
            for x in r["apis"]:
                kinds[x] = kinds.get(x, 0) + 1
        print("止めた API:", sorted(kinds.items(), key=lambda x: -x[1])[:20])
    else:
        for spec in a.calls:
            tid, exp = spec.split(":")
            md = os.path.join("experiments", "outputs", exp, "tasks", tid, "logs", "environment_io.md")
            code = G.code_blocks(md)
            calls, completed, success, instruction, apps = G.replay(tid, code, "h19c_agent")
            b = blocked(calls, instruction)
            rows.append(dict(id=tid, src=exp, success=success, blocked=len(b), apis=sorted({x for x, _ in b})))
            print(tid, exp, "止める書き込み %d %s" % (len(b), sorted({x for x, _ in b})))
    if a.out:
        with open(a.out, "w") as f:
            for r in rows:
                f.write(json.dumps(r) + "\n")


if __name__ == "__main__":
    main()
