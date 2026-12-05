#!/bin/bash
# runner 8: 難しい組 12 件 (bench/results/aw-train-hard12/SELECTION.md) で bench の腕を 1 本、続きから回す。
#   bash bench/run_hard12_arm.sh <腕> [id ...]     (id を省くと 12 件。2 時間の枠に当たらないよう 4 件ずつ渡す)
# 設定: Qwen3.5-4B Q4_K_M、llama.cpp 808d1fe、公式の指示文、32K、温度 0、種 100、--reasoning off、--cache-ram 1024、4 スレッド。
# 返事の記録は ~/w/llm-cache-bench (札はモデルと腕の名前)。行は ~/w/hard-runs/bench_<腕>.jsonl。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
V=$1; shift
IDS=${*:-"6104387_1 6104387_2 6104387_3 afc0fce_1 afc0fce_2 afc0fce_3 22cc237_1 22cc237_2 22cc237_3 34d9492_1 34d9492_2 34d9492_3"}
export BENCH_LLAMA_SERVER=${BENCH_LLAMA_SERVER:-$HOME/w/llama-808/build/bin/llama-server}
export BENCH_THREADS=4 BENCH_ENGINE_ARGS="--cache-ram 1024"
export H20D_LOG=$HOME/w/hard-runs/h20d_$V.jsonl   # 巻き戻しの記録 (位置と回数だけ)
export BENCH_APPWORLD_DIR=$HOME/w/appworld
export BENCH_APPWORLD_PROMPT=$HOME/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
python3 "$HERE/aw_arm.py" --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant "$V" --split train --ids $IDS \
  --out ~/w/hard-runs/bench_$V.jsonl --experiment hard_bench_$V --cache-dir ~/w/llm-cache-bench
