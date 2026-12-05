#!/bin/bash
# runner 13: 易しい 2 組目 12 件で pager と pager_h23 を temp 0.7・種 1〜3 の同じ種の対で回す (spec 2 の割り当て、2026-12-01)。
# 順: pager s1 → h23 s1 → pager s2 → h23 s2 → pager s3 → h23 s3。1 本ずつ、-t 4、--cache-ram 1024、返事の使い回しなし (--cache-dir なし)。
# 裏の処理の 2 時間上限があるので TIMEOUT_MIN (既定 100) で切る。aw_arm.py は済んだ用事を飛ばすので、流し直せば続きから
# (切れた用事は最初から回り直す)。上限で止められた場合は同じ箱で回し直さない (決まり)。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="29caf6f_1 29caf6f_2 29caf6f_3 ccb4494_1 ccb4494_2 ccb4494_3 07b42fd_1 07b42fd_2 07b42fd_3 302c169_2 76f2c72_3 302c169_1"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r13}
mkdir -p $OUTDIR ~/w/aw-out
END=$(( $(date +%s) + ${TIMEOUT_MIN:-100} * 60 ))
for s in ${SEEDS:-1 2 3}; do
 for v in ${ARMS:-pager pager_h23}; do
  out=$OUTDIR/${v}_b_t07_s$s.jsonl
  [ -f $out ] && [ $(wc -l < $out) -ge 12 ] && continue
  left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $v s$s"; exit 3; }
  timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split train --limit 12 \
     --ids $IDS --temperature 0.7 --seed $s --out $out --steps-out $OUTDIR/${v}_b_t07_s$s.steps.jsonl \
     --experiment r13_${v}_b_t07_s$s || { echo "stopped in $v s$s (rc=$?)"; exit 3; }
 done
done
echo "all done"
