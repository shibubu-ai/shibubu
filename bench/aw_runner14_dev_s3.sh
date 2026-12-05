#!/bin/bash
# runner 14: runner 9 の工程から引き取った 1 本 (spec 2、2026-12-01 17:05Z)。
# dev 12 件 (runner 9 と同じ id) で pager_h23、温度 0.7、種 3。設定は runner 9 と同じ:
# llama.cpp 808d1fe、Qwen3.5-4B Q4_K_M、-t 4、--cache-ram 1024、--parallel 1、公式の指示文、返事の使い回しなし (空の置き場、札に |arm=)。
# 裏の処理の 2 時間上限があるので TIMEOUT_MIN (既定 100) で切る。aw_arm.py は済んだ用事を飛ばすので、流し直せば続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="0d8a4ee_2 0d8a4ee_3 37a8675_1 37a8675_2 37a8675_3 3ab5b8b_1 3ab5b8b_2 3ab5b8b_3 df61dc5_1 df61dc5_2 df61dc5_3 383cbac_1"
OUTDIR=${OUTDIR:-~/w/r14}; mkdir -p $OUTDIR ~/w/aw-out
timeout $(( ${TIMEOUT_MIN:-100} * 60 )) ~/w/appworld/venv/bin/python3 bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf \
   --variant pager_h23 --split dev --ids $IDS --temperature 0.7 --seed 3 \
   --out $OUTDIR/pager_h23_t07_s3.jsonl --steps-out $OUTDIR/pager_h23_t07_s3.steps.jsonl \
   --cache-dir ~/w/llm-cache-r14-h23-s3 --experiment pager_h23_t07_s3
echo "rc=$? done=$(wc -l < $OUTDIR/pager_h23_t07_s3.jsonl 2>/dev/null)"
