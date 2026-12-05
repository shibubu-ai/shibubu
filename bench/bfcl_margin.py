#!/usr/bin/env python3
"""Thin OpenAI-compatible proxy that injects logprobs=True, top_logprobs=5
and records per-token top1/top2 probabilities to margin.jsonl without altering responses.
"""
import argparse
import http.server
import json
import math
import os
import threading
import urllib.error
import urllib.request


class MarginProxyHandler(http.server.BaseHTTPRequestHandler):
    upstream = "http://127.0.0.1:8099/v1"
    out_path = "margin.jsonl"
    lock = threading.Lock()
    req_counter = 0

    def log_message(self, format, *args):
        pass

    def _forward(self, method: str):
        path = self.path
        # Normalize if upstream already ends with /v1 and path starts with /v1
        base = self.upstream.rstrip("/")
        if base.endswith("/v1") and path.startswith("/v1/"):
            url = base[:-3] + path
        else:
            url = base + path

        length = int(self.headers.get("Content-Length", "0") or "0")
        raw_body = self.rfile.read(length) if length > 0 else None

        is_chat = method == "POST" and path.rstrip("/").endswith("/chat/completions")
        req_json = None
        forward_body = raw_body

        if is_chat and raw_body:
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
                req_json["logprobs"] = True
                req_json["top_logprobs"] = 5
                forward_body = json.dumps(req_json).encode("utf-8")
            except Exception:
                forward_body = raw_body

        headers = {}
        for k, v in self.headers.items():
            kl = k.lower()
            if kl in ("host", "content-length", "connection", "accept-encoding"):
                continue
            headers[k] = v
        if forward_body is not None:
            headers["Content-Length"] = str(len(forward_body))

        req = urllib.request.Request(url, data=forward_body, headers=headers, method=method)
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:
                resp_body = resp.read()
                status = resp.status
                resp_headers = list(resp.headers.items())
        except urllib.error.HTTPError as e:
            resp_body = e.read()
            status = e.code
            resp_headers = list(e.headers.items())

        if is_chat and status == 200:
            self._record_margin(req_json, resp_body)

        self.send_response(status)
        for k, v in resp_headers:
            kl = k.lower()
            if kl in ("transfer-encoding", "connection", "content-length"):
                continue
            self.send_header(k, v)
        self.send_header("Content-Length", str(len(resp_body)))
        self.end_headers()
        self.wfile.write(resp_body)

    def _record_margin(self, req_json, resp_body: bytes):
        try:
            data = json.loads(resp_body.decode("utf-8"))
        except Exception:
            return
        choices = data.get("choices") or []
        c0 = choices[0] if choices else {}
        lp = c0.get("logprobs")
        content_lps = (lp or {}).get("content") if isinstance(lp, dict) else None

        tokens = []
        if isinstance(content_lps, list):
            for item in content_lps:
                tok = item.get("token", "")
                tops = item.get("top_logprobs") or []
                if tops:
                    p1 = math.exp(tops[0]["logprob"])
                    p2 = math.exp(tops[1]["logprob"]) if len(tops) > 1 else 0.0
                    t2 = tops[1].get("token") if len(tops) > 1 else None
                else:
                    p1 = math.exp(item["logprob"]) if "logprob" in item else 0.0
                    p2 = 0.0
                    t2 = None
                tokens.append({
                    "token": tok,
                    "top1_prob": round(p1, 6),
                    "top2_prob": round(p2, 6),
                    "margin": round(p1 - p2, 6),
                    "top2_token": t2,
                })

        msgs = (req_json or {}).get("messages") or []
        user_head = ""
        for m in reversed(msgs):
            if m.get("role") == "user":
                user_head = str(m.get("content", ""))[:120]
                break

        msg = c0.get("message") or {}
        with self.lock:
            idx = MarginProxyHandler.req_counter
            MarginProxyHandler.req_counter += 1
            rec = {
                "req_idx": idx,
                "user_head": user_head,
                "has_logprobs": bool(tokens),
                "has_tool_calls": bool(msg.get("tool_calls")),
                "tool_calls": msg.get("tool_calls"),
                "content": msg.get("content"),
                "tokens": tokens,
            }
            with open(self.out_path, "a", encoding="utf-8") as f:
                f.write(json.dumps(rec, ensure_ascii=False) + "\n")

    def do_GET(self):
        self._forward("GET")

    def do_POST(self):
        self._forward("POST")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8098)
    ap.add_argument("--upstream", default="http://127.0.0.1:8099/v1")
    ap.add_argument("--out", default="margin.jsonl")
    args = ap.parse_args()

    MarginProxyHandler.upstream = args.upstream
    MarginProxyHandler.out_path = args.out
    if os.path.exists(args.out):
        os.remove(args.out)

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", args.port), MarginProxyHandler)
    print(f"bfcl_margin ready on 127.0.0.1:{args.port} -> {args.upstream}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
