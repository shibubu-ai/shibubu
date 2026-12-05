#!/bin/bash
# runner 40 (baselines 箱 B): AppWorld 易しい 1 組目 12 件 (train) で plain と planexec を 1 本ずつ、同じ箱・同じ設定で。
# 設定: Qwen3.5-4B Q4_K_M、llama.cpp 808d1fe、-t 4、--cache-ram 1024、32K、--reasoning off、温度 0、種 100、返事の使い回しなし。
# 流し方: cd ~ && setsid nohup bash <このファイル> >/dev/null 2>&1 </dev/null &  (2 時間の上限を越えて生きる。aw_arm.py は済んだ用事を飛ばすので、止まっても続きから)
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama.cpp/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
mkdir -p ~/w/aw-out
IDS="e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r40}
mkdir -p $OUTDIR
for v in ${ARMS:-plain planexec}; do
  PLANEXEC_LOG=$OUTDIR/${v}_plans.jsonl $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
     --ids $IDS --out $OUTDIR/${v}_t4.jsonl --steps-out $OUTDIR/${v}_t4.steps.jsonl --experiment r40_${v}_t4 \
     || { echo "stopped in $v (rc=$?)"; exit 3; }
done
echo "all done"
