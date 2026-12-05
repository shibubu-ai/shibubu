"""本物の MCP サーバー (stdio、JSON-RPC 2.0、MCP 2025-06-18 の最小限: initialize、tools/list、tools/call)。

計測台の腕 mcp / mcp_search が子プロセスとして立て、今のエージェントと同じ道で道具を出し入れする。
道具の一覧はファイル (環境変数 MCP_TOOLS_FILE) から毎回読む。問題ごとに道具が変わるので、
クライアントは問題が変わるたびに notifications/tools/list_changed を受けた体で tools/list を呼び直す。
tools/call は BFCL の問題に本物の実装がないので、呼び出しを受け取って引数をそのまま返す (結果の文字)。
外のライブラリは使わない (標準入出力の 1 行 1 メッセージ)。
"""
import json, os, sys


def tools():
    p = os.environ.get("MCP_TOOLS_FILE")
    return json.load(open(p)) if p and os.path.exists(p) else []


def reply(i, result=None, error=None):
    m = {"jsonrpc": "2.0", "id": i}
    m["error" if error else "result"] = error or result
    sys.stdout.write(json.dumps(m, ensure_ascii=False) + "\n")
    sys.stdout.flush()


for line in sys.stdin:
    try:
        req = json.loads(line)
    except ValueError:
        continue
    method, i = req.get("method"), req.get("id")
    if i is None:  # 通知
        continue
    if method == "initialize":
        reply(i, {"protocolVersion": "2025-06-18", "capabilities": {"tools": {"listChanged": True}},
                  "serverInfo": {"name": "murasaki-bench", "version": "0.1"}})
    elif method == "tools/list":
        # MCP 2026-07-28 の推奨: 道具の並びを固定する (名前の順)。前置きの使い回しが効くように
        reply(i, {"tools": sorted(tools(), key=lambda t: t["name"])})
    elif method == "tools/call":
        p = req.get("params", {})
        names = {t["name"] for t in tools()}
        if p.get("name") not in names:
            reply(i, {"content": [{"type": "text", "text": "error: unknown tool %s" % p.get("name")}], "isError": True})
        else:
            out = {"ok": True, "tool": p["name"], "arguments": p.get("arguments", {})}
            # 出力の形: 文字に加えて structuredContent も返す (MCP 2025-06-18 以降の推奨)
            reply(i, {"content": [{"type": "text", "text": json.dumps(out, ensure_ascii=False)}], "structuredContent": out, "isError": False})
    else:
        reply(i, error={"code": -32601, "message": "method not found"})
