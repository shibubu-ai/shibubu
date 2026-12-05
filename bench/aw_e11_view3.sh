#!/bin/bash
# E11 view_v3: 易しい A 組 6 件 (dev)、温度 0、種 100、-t 4、--cache-ram 1024。ARMS で腕を選ぶ (既定 pager_h23_view3)。止まっても流し直せば続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="${IDS:-e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3}"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/e11}; mkdir -p $OUTDIR
for v in ${ARMS:-pager_h23_view3}; do
  $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split dev --limit 12 \
     --ids $IDS --temperature 0 --seed 100 --experiment e11_${v}_A6 \
     --out $OUTDIR/${v}_A6.jsonl --steps-out $OUTDIR/${v}_A6.steps.jsonl
done
echo "all done"
