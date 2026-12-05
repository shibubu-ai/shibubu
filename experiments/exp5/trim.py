"""計測 5: 道具の結果を読み直す手順のうち、どこが本当に要るか。
計測 4 と同じ 20 回の会話 (短い形式) で、1 回ごとに読み込む部分を削って比べる。
  T0: v0 と同じ (結果を <tool_response> で包んで user 発言にし、次の依頼は別の user 発言、毎回空の <think>)
  T1: 毎回の空の <think></think> をなくす
  T2: 結果と次の依頼を 1 つの user 発言にまとめ、<tool_response> の包みをなくす (空の <think> は残す)
  T3: 結果を戻さない (この 20 問はそれぞれ独立なので、結果がなくても解ける。下限の目安。空の <think> は残す)
llama-server を --port 8099 で起動してから実行する。
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp4"))
import stack as S
B = S.B

def session(mode):
    S.post("/completion", {"prompt": "x", "n_predict": 1, "cache_prompt": False, "id_slot": 0})
    g = B.gram_c2()
    think = "" if mode == "T1" else "<think>\n\n</think>\n\n"
    hist = "<|im_start|>system\n%s<|im_end|>\n" % B.SYS_C2
    pending = ""  # T2: 次の依頼と一緒に送る結果
    tot = dict(prefill_ms=0, prefill_tok=0, decode_ms=0, gen_tok=0, wall_ms=0, ok=0)
    for c in B.cases:
        if mode == "T2" and pending:
            user = "Result: %s\n\n%s" % (pending, c["q"])
        else:
            user = c["q"]
        p = hist + "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s" % (user, think)
        w = time.time()
        r = S.post("/completion", {"prompt": p, "n_predict": 96, "cache_prompt": True, "id_slot": 0,
                                   "temperature": 0, "grammar": g, "stop": ["<|im_end|>"]})
        w = (time.time() - w) * 1000
        t = r["timings"]
        tot["prefill_ms"] += t["prompt_ms"]; tot["prefill_tok"] += t["prompt_n"]
        tot["decode_ms"] += t["predicted_ms"]; tot["gen_tok"] += t["predicted_n"]; tot["wall_ms"] += w
        name, args = B.parse_c2(r["content"])
        tot["ok"] += int(name == c["tool"] and all(s.lower() in args.lower() for s in c["args"]))
        result = json.dumps({"ok": True, "tool": name})
        hist = p + r["content"] + "<|im_end|>\n"
        if mode in ("T0", "T1"):
            hist += "<|im_start|>user\n<tool_response>\n%s\n</tool_response><|im_end|>\n" % result
        elif mode == "T2":
            pending = result
    n = len(B.cases)
    out = {k: (v / n if k != "ok" else v) for k, v in tot.items()} | {"mode": mode}
    print("%s ok %2d/%d  prefill/call %5.1f tok %5.0f ms  decode/call %5.1f tok %5.0f ms  wall/call %5.0f ms" % (
        mode, out["ok"], n, out["prefill_tok"], out["prefill_ms"], out["gen_tok"], out["decode_ms"], out["wall_ms"]))
    return out

if __name__ == "__main__":
    res = [session(m) for m in ("T0", "T1", "T2", "T3")]
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_run.json"), "w"), indent=1)
