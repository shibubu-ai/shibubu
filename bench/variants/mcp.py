"""A1 (SPEC 15.4): 本物の MCP のサーバー越しに道具を使う、今のふつうの形。
  - 道具は MCP サーバー (bench/mcp_server.py、stdio) が出す。問題ごとに tools/list で一覧を取り直す
  - クライアントは毎回の依頼に道具の説明を全部入れる (inputSchema を OpenAI の tools に写す)
  - モデルは JSON で呼ぶ (plain と同じ /v1/chat/completions)
  - 呼び出しは tools/call でサーバーへ送り、結果を文字で受け取る
モデルへの依頼は plain と同じなので、plain との差は「運ぶ道の費用」(tools/list と tools/call の往復と、
道具の説明の写し替え) だけになる。モデルの外の時間は tool_ms に入れる。
結果を読ませて最後の答えを書かせる 2 往復目はしない (plain もしないので、比べる形を揃える)。"""
import json, os, subprocess, sys, tempfile, time
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bfcl
from plain import Variant as Plain

SERVER = os.path.join(os.path.dirname(__file__), "..", "mcp_server.py")


class MCPClient:
    def __init__(self):
        self.file = tempfile.NamedTemporaryFile("w", suffix=".json", delete=False).name
        self.p = subprocess.Popen([sys.executable, SERVER], stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
                                  env=dict(os.environ, MCP_TOOLS_FILE=self.file))
        self.n = 0
        self.rpc("initialize", {"protocolVersion": "2025-06-18", "capabilities": {}, "clientInfo": {"name": "bench", "version": "0"}})
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}) + "\n"); self.p.stdin.flush()

    def rpc(self, method, params):
        self.n += 1
        self.p.stdin.write(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params}, ensure_ascii=False) + "\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())["result"]

    def serve(self, functions):
        """サーバー側の道具を、この問題の道具に入れ替える (サーバーが list_changed を出した状態)。"""
        mcp_tools = [{"name": t["function"]["name"], "description": t["function"]["description"],
                      "inputSchema": t["function"]["parameters"]} for t in bfcl.to_openai_tools(functions)]
        json.dump(mcp_tools, open(self.file, "w"), ensure_ascii=False)


class Variant(Plain):
    name = "mcp"
    stage = "MCP-1 (基準、MCP 越し)"
    layer = "なし (今のやり方: MCP サーバー越し)"
    about = "本物の MCP サーバー (stdio) から tools/list で道具を取り (並びは名前で固定、MCP 2026-07-28 の推奨)、毎回の依頼に全部入れ、JSON で呼び、tools/call で送る (結果は文字と structuredContent)"

    def __init__(self, engine):
        super().__init__(engine)
        self.c = MCPClient()

    def pick(self, q, tools):
        return tools

    def bfcl(self, q):
        t0 = time.time()
        self.c.serve(q["function"])
        listed = self.c.rpc("tools/list", {})["tools"]
        tools = self.pick(q, [{"type": "function", "function": {"name": x["name"], "description": x["description"], "parameters": x["inputSchema"]}}
                              for x in listed])
        t_list = time.time() - t0
        r = self.e.chat(q["question"][0], tools=tools)
        t1 = time.time()
        msg = r["choices"][0]["message"]
        calls = []
        for tc in msg.get("tool_calls") or []:
            f = tc["function"]
            try:
                a = json.loads(f["arguments"]) if isinstance(f["arguments"], str) else f["arguments"]
            except ValueError:
                a = f["arguments"]
            calls.append({f["name"]: a})
            self.c.rpc("tools/call", {"name": f["name"], "arguments": a if isinstance(a, dict) else {}})
        t_call = time.time() - t1
        u, tm = r.get("usage", {}), r.get("timings", {})
        return {"calls": calls, "prompt_tok": u.get("prompt_tokens"), "gen_tok": u.get("completion_tokens"),
                "prompt_ms": tm.get("prompt_ms"), "gen_ms": tm.get("predicted_ms"), "tool_ms": (t_list + t_call) * 1000,
                "ms": (time.time() - t0) * 1000, "n_tools_shown": len(tools), "raw": json.dumps(msg, ensure_ascii=False)[:600]}
