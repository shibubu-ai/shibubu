#!/bin/bash
# E11 view_v3 の B 組 (60d0b5b_1〜3、7d7fbf6_1〜3)、温度 0、種 100、-t 4、--cache-ram 1024。
# ARMS と IDS で選ぶ。TIMEOUT_MIN で 2 時間の上限に収める。止まっても流し直せば続きから (同じ箱でやり直すのは打ち切りのとき以外)。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="${IDS:-60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3}"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/e11B}; mkdir -p $OUTDIR
END=$(( $(date +%s) + ${TIMEOUT_MIN:-100} * 60 ))
for v in ${ARMS:-pager_h23_view3}; do
  left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $v"; exit 3; }
  timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split dev --limit 12 \
     --ids $IDS --temperature 0 --seed 100 --experiment e11B_${v} \
     --out $OUTDIR/${v}_B6.jsonl --steps-out $OUTDIR/${v}_B6.steps.jsonl 2> $OUTDIR/${v}.err || { echo "stopped in $v (rc=$?)"; exit 3; }
done
echo "all done"
