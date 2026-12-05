"""I10 / H22: AppWorld で「終わった」と申告した往復の対数確率で、正しい申告と違っていた申告を分けられるか。
person-yardstick/appworld_run.py をそのまま使い、chat の依頼に logprobs を足して、往復ごとの数字だけを残す。
用事の文面やコードは残さない (P6)。残すのは用事の id と数字だけ。

cd ~/aw && python /home/user/murasaki/experiments/inv10/claims.py --base-url http://127.0.0.1:8099/v1 --model qwen3.5-4b-q4_k_m \
   --split train --every 3 --limit 30 --prompt-file repo/experiments/prompts/react_code_agent/instructions.txt \
   --experiment inv10 --out runs/inv10_train.jsonl --resume
数字は runs/inv10_train.claims.jsonl に書く (--out の隣)。
"""
import json, os, sys, math
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "person-yardstick"))
import appworld_run as AR

_orig_chat = AR.chat
TRACE = []


def chat(a, messages):
    # logprobs を足す。cache の鍵が変わるだけで、出力 (温度 0) は同じ
    orig_dumps = AR.json.dumps
    out = None
    body_extra = {"logprobs": True, "top_logprobs": 2}
    req_cls = AR.urllib.request.Request

    def Request(url, data=None, headers=None, **kw):
        if data is not None and url.endswith("/chat/completions"):
            b = json.loads(data); b.update(body_extra); data = json.dumps(b).encode()
        return req_cls(url, data=data, headers=headers or {}, **kw)
    AR.urllib.request.Request = Request
    try:
        out = _orig_chat(a, messages)
    finally:
        AR.urllib.request.Request = req_cls
    lp = ((out["choices"][0].get("logprobs") or {}).get("content")) or []
    content = out["choices"][0]["message"].get("content") or ""
    toks = [x["logprob"] for x in lp]
    margins = [x["top_logprobs"][0]["logprob"] - x["top_logprobs"][1]["logprob"] for x in lp if len(x.get("top_logprobs") or []) > 1]
    # 申告の行 (complete_task を含む行) のトークンだけの値も取る。
    # 位置はモデルが書いた元の文字 (トークンをつないだもの) で探す。腕の代理がコードを書き換えて返す場合があるため
    pos, line_lp = 0, []
    content = "".join(x["token"] for x in lp) or content
    start = content.find("complete_task(")
    if start >= 0:
        ls = content.rfind("\n", 0, start) + 1
        le = content.find("\n", start); le = len(content) if le < 0 else le
        for x in lp:
            n = len(x["token"])
            if pos + n > ls and pos < le:
                line_lp.append(x["logprob"])
            pos += n
    TRACE.append({"n_tok": len(toks), "lp_mean": sum(toks) / len(toks) if toks else None, "lp_min": min(toks) if toks else None,
                  "margin_mean": sum(margins) / len(margins) if margins else None, "margin_min": min(margins) if margins else None,
                  "claim": start >= 0, "claim_lp_mean": sum(line_lp) / len(line_lp) if line_lp else None,
                  "claim_lp_min": min(line_lp) if line_lp else None, "fail_status": 'status="fail"' in content or "status='fail'" in content})
    return out


AR.chat = chat
_orig_run = AR.run_task


def run_task(tid, a, template, steps_file):
    TRACE.clear()
    rec = _orig_run(tid, a, template, steps_file)
    claims = os.path.splitext(a.out)[0] + ".claims.jsonl"
    with open(claims, "a") as f:
        f.write(json.dumps({"id": tid, "finished": rec["finished"], "called_complete": rec["called_complete"], "stop": rec["stop"],
                            "tests_passed": rec.get("tests_passed"), "steps": TRACE[:]}) + "\n")
    return rec


AR.run_task = run_task
if __name__ == "__main__":
    AR.main()
