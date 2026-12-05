#!/bin/bash
# runner 41 (箱 C): plain と fullcodereflexion を易しい 12 件 (train) で。1 回に 4 件ずつ (2 時間の上限に収める)。
#   ARM=plain CHUNK=1 bash bench/aw_runner41_box_c.sh      CHUNK は 1〜3 (4 件ずつ)
cd /home/user/murasaki
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1 -t 4"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
ALL=(e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3)
C=${CHUNK:-1}; IDS=("${ALL[@]:$(( (C-1)*4 )):4}")
~/w/appworld/venv/bin/python3 bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant ${ARM:-plain} --split train --limit 12 \
   --ids "${IDS[@]}" --out ${OUTDIR:-bench/results/aw41}/${ARM:-plain}.jsonl --steps-out ${OUTDIR:-bench/results/aw41}/${ARM:-plain}.steps.jsonl \
   --experiment r41_${ARM:-plain}
