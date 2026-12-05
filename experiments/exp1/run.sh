#!/usr/bin/env bash
# 計測 1 の再現: prefill 時間を文脈長ごとに測る (llm.asm + Qwen3-0.6B Q8_0)
# 使い方: LLM=/path/to/llm.asm ./run.sh
#   事前に llm.asm で `make inference FAST_Q8=1` と重みの変換 (scripts/export_weights.py) を済ませること
set -euo pipefail
LLM=${LLM:?llm.asm のパスを LLM に指定}
M=${MODEL:-$LLM/models/qwen3-0.6b-q8_0.asmbin}
T=${THREADS:-4}
cd "$(dirname "$0")"
CTX="$(cat tools.json)"
for _ in $(seq 40); do CTX+="$(cat call.txt)$(cat result.txt)"; done
TOK=$("$LLM/build/asm-llm" -m "$M" --raw -p "$CTX" -n 1 -t "$T" -c 8192 --print-tokens 2>&1 \
  | grep PROMPT_TOKENS | sed 's/PROMPT_TOKENS: *//')
for L in 128 256 512 1024 2045; do
  echo -n "L=$L "
  "$LLM/build/asm-llm" -m "$M" --tokens "$(echo "$TOK" | cut -d, -f1-"$L")" -n 24 -t "$T" -c 8192 2>&1 \
    | grep -E "prefill|decode" | tr '\n' ' '
  echo
done
