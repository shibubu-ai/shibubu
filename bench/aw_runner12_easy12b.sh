#!/bin/bash
# runner 12: 易しい 2 組目 (train 13〜24 番目) で aw_arm.py の腕を回す。既定は pager_index2 と、その対の pager。
# lang/run_easy12b_rest.sh (nonstop.py の w16) と台が違うので、pager_index2 の比べる相手は同じ台 (aw_arm) の pager にする。
# 設定は runner 12 の w16 の回に合わせる: -t 2 (BENCH_THREADS)、--cache-ram 0、1 本ずつ。返事の記録は腕ごとに空から。
# 裏の処理の 2 時間上限があるので TIMEOUT_MIN (既定 100) で切る。aw_arm.py は済んだ用事を飛ばすので、流し直せば続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-2}
export BENCH_ENGINE_ARGS="--cache-ram 0 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="29caf6f_1 29caf6f_2 29caf6f_3 ccb4494_1 ccb4494_2 ccb4494_3 07b42fd_1 07b42fd_2 07b42fd_3 302c169_2 76f2c72_3 302c169_1"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r12}
mkdir -p $OUTDIR
END=$(( $(date +%s) + ${TIMEOUT_MIN:-100} * 60 ))
for v in ${ARMS:-pager_index2 pager}; do
  left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $v"; exit 3; }
  timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
     --ids $IDS --out $OUTDIR/${v}_b_t$BENCH_THREADS.jsonl --cache-dir ~/w/llm-cache-r12-$v-t$BENCH_THREADS \
     --experiment r12_${v}_b_t$BENCH_THREADS || { echo "stopped in $v (rc=$?)"; exit 3; }
done
echo "all done"
