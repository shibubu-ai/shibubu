#!/bin/bash
# E15x 段 2: AppWorld dev の易しい 12 件 (4 型 × 3)、Qwen3.5-4B Q4_K_M、808d1fe、-t 4、--cache-ram 1024、温度 0、公式の指示文。
# 使い方: ARM=none|all|same BLOCK=A|B bench/aw_e15x.sh   (ブロック A = 4ec8de5・57c3486 の 6 件、B = 23cf851・383cbac の 6 件。2 時間の上限に TIMEOUT_MIN=105 で切る。同じ箱で回し直さない)
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
case ${BLOCK:?set BLOCK=A|B} in
  A) IDS="4ec8de5_1 4ec8de5_2 4ec8de5_3 57c3486_1 57c3486_2 57c3486_3";;
  B) IDS="23cf851_1 23cf851_2 23cf851_3 383cbac_1 383cbac_2 383cbac_3";;
esac
IDS=${IDS_OVERRIDE:-$IDS}  # 一部だけ回し直す・分けて回すとき: IDS_OVERRIDE="383cbac_2 383cbac_3" TAG=_p2
export E15_ARM=${ARM:?set ARM=none|all|same}
PY=~/w/appworld/venv/bin/python3
OUT=${OUTDIR:-~/w/e15x}; mkdir -p $OUT
timeout $(( ${TIMEOUT_MIN:-105} * 60 )) $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant e15lib --split dev --limit ${LIMIT:-6} \
  --ids $IDS --out $OUT/${ARM}_${BLOCK}${TAG}.jsonl --steps-out $OUT/${ARM}_${BLOCK}${TAG}.steps.jsonl --experiment e15x_${ARM}_${BLOCK}${TAG}; echo "rc=$? $ARM $BLOCK"
