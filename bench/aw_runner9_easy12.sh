#!/bin/bash
# runner 9: SPEC 20 章 Q3 と Q1a を易しい 12 件 (train) で。pager の回 (MoE) と同じ設定。
cd /home/user/murasaki
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"
PY=~/w/appworld/venv/bin/python3
for v in ${ARMS:-pager_q3doc pager_q1field}; do
  $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
     --ids $IDS --out ${OUTDIR:-~/w/r9}/$v.jsonl --cache-dir ~/w/llm-cache
done
