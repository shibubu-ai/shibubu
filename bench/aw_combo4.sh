#!/bin/bash
# combo4: pager_h23 + U1c。易しい dev の 1 型 (3 件: _1 → _2 → _3 の順) を 1 本回す。Qwen3.5-4B Q4_K_M、808d1fe、-t 4、--cache-ram 1024、温度 0、公式の指示文。
# 使い方: TYPE=e85d92a|cf6abd2|60d0b5b|7d7fbf6 bench/aw_combo4.sh  (2 時間の上限に TIMEOUT_MIN=105 で切る。同じ箱で回し直さない。_1 の手順の保存先は U1_STORE)
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
T=${TYPE:?set TYPE}
IDS="${T}_1 ${T}_2 ${T}_3"
export U1_EXPERIMENT=combo4_${T}
export U1_IDS="$IDS" U1_STORE=${U1_STORE:-~/w/combo4/u1_store_${T}.json}
PY=~/w/appworld/venv/bin/python3
OUT=${OUTDIR:-~/w/combo4}; mkdir -p $OUT
timeout $(( ${TIMEOUT_MIN:-105} * 60 )) $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant pager_h23_view3_u1c --split dev --limit 3 \
  --ids $IDS --temperature 0 --seed 100 --experiment combo4_${T} \
  --out $OUT/combo4_${T}.jsonl --steps-out $OUT/combo4_${T}.steps.jsonl; echo "rc=$? $T"
