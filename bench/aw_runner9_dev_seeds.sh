#!/bin/bash
cd /home/user/murasaki
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="0d8a4ee_2 0d8a4ee_3 37a8675_1 37a8675_2 37a8675_3 3ab5b8b_1 3ab5b8b_2 3ab5b8b_3 df61dc5_1 df61dc5_2 df61dc5_3 383cbac_1"
for s in 1 2 3; do
~/w/appworld/venv/bin/python3 bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant pager_h23 --split dev --limit 12 \
   --ids $IDS --temperature 0.7 --seed $s --experiment pager_h23_t07_s$s --out ~/w/r9/pager_h23_t07_s$s.jsonl
done
