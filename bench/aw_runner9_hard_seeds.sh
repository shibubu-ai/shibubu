#!/bin/bash
cd /home/user/murasaki
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="ce359b5_1 ce359b5_2 ce359b5_3 d0b1f43_1 d0b1f43_2 d0b1f43_3 692c77d_1 692c77d_2 692c77d_3 229360a_1 229360a_2 229360a_3"
for s in 1 2; do
~/w/appworld/venv/bin/python3 bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant pager_h23 --split train --limit 12 \
   --ids $IDS --temperature 0.7 --seed $s --experiment pager_h23_t07_hard_s$s --out ~/w/r9/pager_h23_t07_hard_s$s.jsonl
done
