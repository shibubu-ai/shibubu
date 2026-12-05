"""計測 4: 実証済みの技術を 1 台の上で重ねると、道具呼び出し 1 回がどこまで縮むか。
20 回の道具呼び出しが続く 1 つの会話 (exp3 の 20 問を順に依頼) で、各回の呼び出しの生成を測る。
llama-server を --port 8099 で起動してから実行。形式は引数で選ぶ: json | compact
"""
import json, os, sys, time, urllib.request
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp3"))
import bench as B  # exp3 の道具定義・文法・解析を再利用

U = "http://127.0.0.1:8099"
def post(path, body):
    r = urllib.request.Request(U + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())

def session(fmt, label):
    system, grammar, parse = (B.SYS_JSON, B.gram_json(), B.parse_json) if fmt == "json" else (B.SYS_C2, B.gram_c2(), B.parse_c2)
    post("/completion", {"prompt": "x", "n_predict": 1, "cache_prompt": False, "id_slot": 0})  # KV を空にする
    hist = "<|im_start|>system\n%s<|im_end|>\n" % system
    tot = dict(prefill_ms=0, decode_ms=0, gen_tok=0, wall_ms=0, ok=0, draft_acc=0, draft_n=0)
    for c in B.cases:
        p = hist + "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % c["q"]
        w = time.time()
        r = post("/completion", {"prompt": p, "n_predict": 96, "cache_prompt": True, "id_slot": 0,
                                 "temperature": 0, "grammar": grammar, "stop": ["<|im_end|>"]})
        w = (time.time() - w) * 1000
        t = r["timings"]
        tot["prefill_ms"] += t["prompt_ms"]; tot["decode_ms"] += t["predicted_ms"]; tot["gen_tok"] += t["predicted_n"]; tot["wall_ms"] += w
        tot["draft_n"] += t.get("draft_n", 0); tot["draft_acc"] += t.get("draft_n_accepted", 0)
        name, args = parse(r["content"])
        tot["ok"] += int(name == c["tool"] and all(s.lower() in args.lower() for s in c["args"]))
        result = json.dumps({"ok": True, "tool": name})
        hist = p + r["content"] + "<|im_end|>\n<|im_start|>user\n<tool_response>\n%s\n</tool_response><|im_end|>\n" % result
    n = len(B.cases)
    print("%-28s ok %2d/%d  gen_tok/call %5.1f  prefill/call %5.0f ms  decode/call %5.0f ms  wall/call %5.0f ms  draft %d/%d" % (
        label, tot["ok"], n, tot["gen_tok"] / n, tot["prefill_ms"] / n, tot["decode_ms"] / n, tot["wall_ms"] / n, tot["draft_acc"], tot["draft_n"]))
    return {k: (v / n if k not in ("ok",) else v) for k, v in tot.items()} | {"label": label}

if __name__ == "__main__":
    tag = sys.argv[1] if len(sys.argv) > 1 else ""
    out = [session("json", "JSON " + tag), session("compact", "compact " + tag)]
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_%s.json" % (tag or "plain")), "w") as f:
        json.dump(out, f, indent=1)
