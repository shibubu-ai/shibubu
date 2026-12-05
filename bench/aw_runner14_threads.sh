#!/bin/bash
# runner 14: 答えの形の門 (pager_h23) の効きが、スレッド数を変えても残るかを見る (spec 2 の割り当て、2026-12-01)。
# 易しい 1 組目の 12 件、温度 0、pager と pager_h23 を -t 2 と -t 3 で。順は pager t2 → h23 t2 → pager t3 → h23 t3。
# 設定: llama.cpp 808d1fe、Qwen3.5-4B Q4_K_M、--cache-ram 1024、--parallel 1、公式の指示文、1 本ずつ。
# 返事の記録は腕とスレッド数ごとに空の別の置き場 (札は |arm= が入る。スレッド数は置き場の名前で分ける)。
# 裏の処理の 2 時間上限があるので TIMEOUT_MIN (既定 100) で切る。aw_arm.py は済んだ用事を飛ばすので、流し直せば続きから。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r14}
mkdir -p $OUTDIR ~/w/aw-out
END=$(( $(date +%s) + ${TIMEOUT_MIN:-100} * 60 ))
for run in ${RUNS:-pager:2 pager_h23:2 pager:3 pager_h23:3}; do
  v=${run%:*}; t=${run#*:}
  export BENCH_THREADS=$t
  out=$OUTDIR/${v}_t$t.jsonl
  [ -f $out ] && [ $(wc -l < $out) -ge 12 ] && continue
  left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $v t$t"; exit 3; }
  timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train \
     --ids $IDS --out $out --steps-out $OUTDIR/${v}_t$t.steps.jsonl --cache-dir ~/w/llm-cache-r14-$v-t$t \
     --experiment r14_${v}_t$t || { echo "stopped in $v t$t (rc=$?)"; exit 3; }
done
echo "all done"
