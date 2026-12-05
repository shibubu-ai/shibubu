#!/bin/bash
# runner 16: MoE の dev 未見 12 件 (inbox-spec/moe.md) で pager → pager_h23 を温度 0.7、種 2 で 1 本ずつ (spec 2 の割り当て、2026-12-01 17:05Z)。
# 設定は MoE と同じ: Qwen3.5-4B Q4_K_M、llama.cpp 808d1fe、-t 4、--cache-ram 1024、公式の指示文、返事の記録なし (--cache-dir を付けない)。
# aw_arm.py は済んだ用事を飛ばすので、止まっても流し直せば続きから。通常の裏の仕事 (run_in_background) で、IDS=3 件ずつの区切りで流す (spec 2 の決め、setsid は使わない)。
cd "$(dirname "$0")/.."
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=~/w/llama-808/build/bin/llama-server
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
IDS="${IDS:-0d8a4ee_1 23cf851_1 37a8675_1 383cbac_1 396c5a2_1 3ab5b8b_1 4fab96f_1 57c3486_1 6171bbc_1 68ee2c9_1 6bdbc26_1 6c2c621_1}"
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/r16}
SEED=${SEED:-2}
mkdir -p $OUTDIR
for v in ${ARMS:-pager pager_h23}; do
  echo "$v s$SEED start $(date -u +%FT%TZ)"
  $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split dev --limit ${LIMIT:-12} \
     --ids $IDS --temperature 0.7 --seed $SEED --experiment r16_${v}_moedev12_s$SEED \
     --out $OUTDIR/${v}_moedev12_s$SEED.jsonl --steps-out $OUTDIR/${v}_moedev12_s$SEED.steps.jsonl
  echo "$v s$SEED end $(date -u +%FT%TZ)"
done
echo "all done"
