#!/bin/bash
# mid12: train のうち、どの組にも入っていない用事から id 順に 12 件。pager と pager_h23 を 1 本ずつ (spec 2、2026-12-01)。
# 公式の指示文つき、返事の使い回しなし (--cache-dir なし)、4 スレッド。--resume で途中から続く。
cd "$(dirname "$0")/.."
export BENCH_APPWORLD_DIR=$HOME/w/appworld BENCH_APPWORLD_PROMPT=$HOME/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt BENCH_THREADS=4 BENCH_ENGINE_ARGS="--cache-ram 1024"
IDS="229360a_1 229360a_2 229360a_3 22cc237_3 27e1026_1 27e1026_2 27e1026_3 287e338_1 287e338_2 287e338_3 2a163ab_1 2a163ab_2"
for V in pager pager_h23; do
  python3 bench/aw_arm.py --model $HOME/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $V --split train --ids $IDS --experiment mid12_${V}_t4 --out bench/results/aw/mid12_${V}_t4.jsonl
done
