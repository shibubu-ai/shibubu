#!/bin/bash
# runner 39: 箱 A (実装 0 行の 3 腕 + plain)、AppWorld 易しい 1 組目 12 件 (train)、-t 4、--cache-ram 1024、808d1fe、温度 0。
# 使い方: ARM=plain|codeonly|guided|apifilter bench/aw_runner39_boxA.sh   (1 本ずつ。2 時間の上限に TIMEOUT_MIN=105 で切る)
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"
PY=~/w/appworld/venv/bin/python3
v=${ARM:?set ARM}
mkdir -p ~/w/r39
timeout $(( ${TIMEOUT_MIN:-105} * 60 )) $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
  --ids $IDS --out ~/w/r39/${v}_t4.jsonl --steps-out ~/w/r39/${v}_t4.steps.jsonl --cache-dir ~/w/llm-cache-r39-$v \
  --experiment r39_${v}_t4; echo "rc=$? $v"
