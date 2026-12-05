"""基準: 同じモデルを今のエージェントと同じように使う。
llama-server の OpenAI 互換 API (/v1/chat/completions) に tools を渡し、返ってきた tool_calls (JSON) を読む。
文法の強制なし、思考なし、温度 0。"""
import json, time, sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bfcl


class Variant:
    name = "plain"
    stage = "基準"
    layer = "なし (基準)"
    about = "基準。OpenAI 互換 API に tools を渡し、モデルが書く JSON の tool_calls を読む"

    def __init__(self, engine):
        self.e = engine

    def bfcl(self, q):
        t = time.time()
        r = self.e.chat(q["question"][0], tools=bfcl.to_openai_tools(q["function"]))
        ms = (time.time() - t) * 1000
        msg = r["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            f = tc["function"]
            try:
                a = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
            except ValueError:
                a = f["arguments"]
            calls.append({f["name"]: a})
        u, tm = r.get("usage", {}), r.get("timings", {})
        return {"draft_n": tm.get("draft_n"), "draft_accepted": tm.get("draft_n_accepted"), "calls": calls, "prompt_tok": u.get("prompt_tokens"), "gen_tok": u.get("completion_tokens"),
                "prompt_ms": tm.get("prompt_ms"), "gen_ms": tm.get("predicted_ms"),
                "ms": ms, "raw": json.dumps(msg, ensure_ascii=False)[:600]}

    def longqa(self, q):
        t = time.time()
        r = self.e.complete(q["prompt"], n_predict=q.get("max_new", 32), stop=["<|im_end|>", "\n"])
        tm = r["timings"]
        return {"answer": r["content"], "prompt_tok": tm["prompt_n"], "gen_tok": tm["predicted_n"], "prompt_ms": tm["prompt_ms"], "gen_ms": tm["predicted_ms"],
                "ms": (time.time() - t) * 1000, "ttft_ms": tm["prompt_ms"], "prep_ms": 0}

    def gen(self, q):
        t = time.time()
        r = self.e.complete(q["prompt"], n_predict=q["n"], ignore_eos=True, n_probs=0, return_tokens=True)
        tm = r["timings"]
        return {"tokens": r.get("tokens", []), "text": r["content"], "prompt_tok": tm["prompt_n"], "gen_tok": tm["predicted_n"], "prompt_ms": tm["prompt_ms"], "gen_ms": tm["predicted_ms"],
                "ms": (time.time() - t) * 1000, "tok_s": tm["predicted_per_second"]}

    def appworld_base_url(self):
        return self.e.url + "/v1"
