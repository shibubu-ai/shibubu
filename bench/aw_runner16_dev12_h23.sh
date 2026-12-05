#!/bin/bash
# runner 16: runner 1 の dev 12 件 (bench/results/aw-dev12/SELECTION.md) で pager_h23 を温度 0.7、種 SEED (既定 1) で 1 本 (spec 2 の割り当て、2026-12-02)。
# 設定は MoE と同じ: Qwen3.5-4B Q4_K_M、llama.cpp 808d1fe、-t 4、--cache-ram 1024、公式の指示文、返事の記録なし (--cache-dir を付けない)。
# aw_arm.py は済んだ用事を飛ばすので、止まっても流し直せば続きから。通常の裏の仕事 (run_in_background) で、IDS=3 件ずつの区切りで流す (spec 2 の決め、setsid は使わない)。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="${IDS:-530b157_1 530b157_2 530b157_3 4ec8de5_1 4ec8de5_2 4ec8de5_3 b119b1f_1 b119b1f_2 b119b1f_3 d4e9306_2 d4e9306_3 0d8a4ee_1}"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r16}
SEED=${SEED:-1}
mkdir -p $OUTDIR
for v in ${ARMS:-pager_h23}; do
  echo "$v s$SEED start $(date -u +%FT%TZ)"
  $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split dev --limit ${LIMIT:-12} \
     --ids $IDS --temperature 0.7 --seed $SEED --experiment r16_${v}_dev12r1_s$SEED \
     --out $OUTDIR/${v}_dev12r1_s$SEED.jsonl --steps-out $OUTDIR/${v}_dev12r1_s$SEED.steps.jsonl
  echo "$v s$SEED end $(date -u +%FT%TZ)"
done
echo "all done"
