#!/bin/bash
# runner 13: runner 17 が上限で止まった、易しい 2 組目の pager_h23 温度 0.7 種 2 の残り 10 件 (spec 2、2026-12-01 20:53Z)。
# 設定は runner 17 と同じ (-t 4、--cache-ram 1024、808d1fe、公式の指示文、使い回しなし)。TIMEOUT_MIN (既定 100) で切り、流し直すと続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="29caf6f_3 ccb4494_1 ccb4494_2 ccb4494_3 07b42fd_1 07b42fd_2 07b42fd_3 302c169_2 76f2c72_3 302c169_1"
mkdir -p ~/w/r13 ~/w/aw-out
timeout $(( ${TIMEOUT_MIN:-100} * 60 )) ~/w/appworld/venv/bin/python3 bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf \
   --variant pager_h23 --split train --limit 12 --ids $IDS --temperature 0.7 --seed 2 \
   --out ~/w/r13/pager_h23_easy12b_t07_s2.jsonl --steps-out ~/w/r13/pager_h23_easy12b_t07_s2.steps.jsonl \
   --experiment pager_h23_easy12b_t07_s2
echo "rc=$?"
