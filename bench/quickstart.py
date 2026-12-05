#!/usr/bin/env python3
"""Minimal Quickstart CLI to try shibubu's inference-time paging on any OpenAI-compatible server."""
from __future__ import annotations

import argparse
import json
import sys
import urllib.request

from bench.variants.pager_h23_v4 import QUESTION_V2

MAX_OUT_CHARS = 18000


def chat_completion(base_url: str, model: str, messages: list[dict], temperature: float = 0.0) -> str:
    url = base_url.rstrip("/") + "/chat/completions"
    payload = json.dumps({
        "model": model,
        "messages": messages,
        "temperature": temperature,
    }).encode("utf-8")
    req = urllib.request.Request(url, data=payload, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    return data["choices"][0]["message"]["content"]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Try shibubu bounded observation paging on any OpenAI-compatible API.")
    parser.add_argument("--base-url", default="http://127.0.0.1:8080/v1", help="OpenAI-compatible base URL")
    parser.add_argument("--model", default="local-model", help="Model name")
    parser.add_argument("--task", required=True, help="Task prompt to send")
    parser.add_argument("--arm", choices=["plain", "pager_h23_v4"], default="pager_h23_v4", help="Execution mode")
    args = parser.parse_args(argv)

    messages: list[dict] = []
    if args.arm == "pager_h23_v4":
        messages.append({"role": "system", "content": QUESTION_V2})
    messages.append({"role": "user", "content": args.task})

    reply = chat_completion(args.base_url, args.model, messages)
    if args.arm == "pager_h23_v4" and len(reply) > MAX_OUT_CHARS:
        reply = reply[:MAX_OUT_CHARS] + f"\n... [truncated {len(reply) - MAX_OUT_CHARS} chars]"
        print("[shibubu] output guarded/paged", file=sys.stderr)

    print(reply)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
