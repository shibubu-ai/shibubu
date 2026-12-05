"""guided 系の腕 (guided_seam2 など) を、OpenAI 互換の chat の口として出す。公式の BFCL-V4 の道具 (bfcl generate) から
plain と同じ形で呼べるようにするため (bench/bfcl4_shards.md)。

  python3 bench/guided_openai.py ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant guided_seam2 --port 8098
  OPENAI_BASE_URL=http://127.0.0.1:8098/v1 bfcl generate --model openbmb/MiniCPM-SALA-FC ...

受けた messages と tools を、腕の bfcl(q) にそのまま渡す (q = {"question": [messages], "function": tools の中身})。
腕は「呼ぶか」を最初の 1 トークンで決め、呼ぶなら決まった文字を言語が書き、選ぶところだけをモデルに書かせる。
呼ばなかったときの返事の文は、腕が読んだ最初のトークンだけ (guided は文を書かせない)。多段では、呼ばない返事でその段が終わる。
1 往復目の KV の使い回しは許す (基準と時間を比べる回ではないので、fresh の読み直しはしない)。
"""
import argparse, json, os, sys, time, uuid
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "variants"))
import engine as E
import tasks  # noqa: F401  (variants の読み込みに要る)
import variants


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model")
    ap.add_argument("--variant", default="guided_seam2")
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--engine-port", type=int, default=8190)
    ap.add_argument("--ctx", type=int, default=16384)
    a = ap.parse_args()
    V = variants.load(a.variant)
    eng = E.Engine(a.model, port=a.engine_port, ctx=a.ctx, extra=["--reasoning", "off"])
    v = V(eng)
    go = v._go
    v._go = lambda prompt, grammar, n, acc, fresh=False: go(prompt, grammar, n, acc, False)
    log = open(os.environ.get("GUIDED_OPENAI_LOG", os.devnull), "a")

    class H(BaseHTTPRequestHandler):
        def log_message(self, *x):
            pass

        def _send(self, code, obj):
            data = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            self._send(200, {"object": "list", "data": [{"id": a.variant, "object": "model"}]})

        def do_POST(self):
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if not self.path.endswith("/chat/completions"):
                return self._send(404, {"error": "only /v1/chat/completions"})
            tools = body.get("tools") or []
            fns = [t["function"] for t in tools if t.get("type") == "function"]
            t0 = time.time()
            if fns:
                try:
                    r = v.bfcl({"question": [body["messages"]], "function": fns, "id": "proxy"})
                except Exception as ex:  # 腕が落ちたら、呼ばない返事として返す (記録に残す)
                    r = {"calls": [], "raw": "", "prompt_tok": 0, "gen_tok": 0, "error": repr(ex)[:300]}
            else:
                c = eng.chat(body["messages"], max_tokens=512)
                msg = c["choices"][0]["message"]
                r = {"calls": [], "raw": msg.get("content") or "", "prompt_tok": c["usage"]["prompt_tokens"], "gen_tok": c["usage"]["completion_tokens"]}
            calls = [{"id": "call_" + uuid.uuid4().hex[:12], "type": "function",
                      "function": {"name": next(iter(c)), "arguments": json.dumps(next(iter(c.values())), ensure_ascii=False)}}
                     for c in r["calls"]]
            msg = {"role": "assistant", "content": None if calls else (r.get("raw") or "")}
            if calls:
                msg["tool_calls"] = calls
            log.write(json.dumps({"n_calls": len(calls), "prompt_tok": r.get("prompt_tok"), "gen_tok": r.get("gen_tok"),
                                  "ms": (time.time() - t0) * 1000, "error": r.get("error")}) + "\n"); log.flush()
            self._send(200, {"id": "chatcmpl-" + uuid.uuid4().hex[:12], "object": "chat.completion", "created": int(time.time()),
                             "model": a.variant, "choices": [{"index": 0, "message": msg, "finish_reason": "tool_calls" if calls else "stop"}],
                             "usage": {"prompt_tokens": r.get("prompt_tok") or 0, "completion_tokens": r.get("gen_tok") or 0,
                                       "total_tokens": (r.get("prompt_tok") or 0) + (r.get("gen_tok") or 0)}})

    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    print("ready on %d (%s)" % (a.port, a.variant), flush=True)
    try:
        srv.serve_forever()
    finally:
        eng.stop()


if __name__ == "__main__":
    main()
