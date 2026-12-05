#!/bin/bash
# AppWorld dev の 6 件 (spec の基準と同じ: --every 3 --limit 6) で腕を順に回す。./data のある場所で動かす。
# 前提: llama-server が 8099 で --parallel 3 で立っている (ENGINE に版と設定を書く)。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/runs}
PROMPT=${PROMPT:-appworld-repo/experiments/prompts/react_code_agent/instructions.txt}
ENGINE=${ENGINE:-"llama.cpp 808d1fe llama-server -t 4 -c 98304 --parallel 3 --jinja --reasoning off; Qwen3.5-4B-Q4_K_M; CPU 4 cores"}
mkdir -p "$OUT"
arm() {  # 名前 腕 追加の引数...
  name=$1; parts=$2; shift 2
  [ -f "$OUT/$name/done" ] && return
  # 途中で止まった腕は続きから (nonstop.py が結果のある用事を飛ばす)
  python "$HERE/nonstop.py" run --split dev --every 3 --limit 6 --parts "$parts" --prompt-file "$PROMPT" \
     --state "$OUT/$name" --experiment "ns_$name" --engine-note "$ENGINE" "$@" && touch "$OUT/$name/done"
}
arm a1 A1
arm a1_a5_crash A1,A5 --crash-rate 1
arm a1_a2_delay A1,A2 --concurrency 2 --tool-L 20 --tool-C 20
arm a1_a2_a7_delay A1,A2,A7 --concurrency 2 --tool-L 20 --tool-C 20
