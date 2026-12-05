#!/bin/bash
# runner 42 (箱 D): 先行者の足場 3 役 threeroles を、同じ回の plain と対で。AppWorld 易しい 1 組目 (train)。
# 使い方: IDS="e85d92a_1 e85d92a_2" ARMS="plain threeroles" bash bench/aw_runner42_box_d.sh   (速い 2 件)
#         IDS 省略で 12 件。TIMEOUT_MIN で 2 時間の上限に収まる区切り。流し直すと続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS=${IDS:-"e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"}
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r42}
END=$(( $(date +%s) + ${TIMEOUT_MIN:-100} * 60 ))
for v in ${ARMS:-plain threeroles}; do
  left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $v"; exit 3; }
  timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
     --ids $IDS --out $OUTDIR/${v}.jsonl --steps-out $OUTDIR/${v}.steps.jsonl --cache-dir ~/w/llm-cache-r42 \
     --experiment r42_$v 2> $OUTDIR/${v}.err || { echo "stopped in $v (rc=$?)"; exit 3; }
done
echo "all done"
