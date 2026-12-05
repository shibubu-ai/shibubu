#!/bin/bash
# runner 21: AppWorld test_normal の余り K (既定 0) を plain と pager_h23 で回す (SPEC 19.9、inbox-spec/TEST-normal-protocol.md)。
# 凍らせた設定: llama.cpp 808d1fe、Qwen3.5-4B Q4_K_M、-t 4、--cache-ram 1024、温度 0、32K、50 往復、max_tokens 1024。返事の使い回しなし (--cache-dir なし)。
# 1 件ごとに plain → pager_h23。裏の仕事の 2 時間上限に収めるため、CHUNK (0 始まり) で PER 件ずつに切り、TIMEOUT_MIN (既定 110) で止める。
# aw_arm.py は済んだ用事を飛ばすので、別の区切りを流せば続きから。
cd "$(dirname "$0")/.."
K=${K:-0}; CHUNK=${CHUNK:-0}; PER=${PER:-5}
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=4
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r21}; mkdir -p $OUTDIR
IDS=$($PY -c "
ids=sorted(l.strip() for l in open('$BENCH_APPWORLD_DIR/data/datasets/test_normal.txt') if l.strip())
mine=[x for i,x in enumerate(ids) if i%8==$K]
print(' '.join(mine[$CHUNK*$PER:($CHUNK+1)*$PER]))")
END=$(( $(date +%s) + ${TIMEOUT_MIN:-110} * 60 ))
for id in $IDS; do
  for v in plain pager_h23; do
    left=$(( END - $(date +%s) )); [ $left -le 60 ] && { echo "time up before $id $v"; exit 3; }
    timeout $left $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split test_normal --limit 1 \
       --ids $id --out $OUTDIR/tn_r${K}_$v.jsonl --experiment r21_tn_r${K}_$v || { echo "stopped in $id $v (rc=$?)"; exit 3; }
  done
done
echo "chunk $CHUNK done"
