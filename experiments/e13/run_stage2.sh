#!/bin/bash
# E13 段 2: AppWorld dev の易しい 12 件 (段 0 の規則で選んだ id) を、腕 A (pager_h23_pyfix) と腕 B (pager_h23_isa) で回す。
#   使い方: run_stage2.sh <腕> <ポート> "<id ...>" [温度]    例: run_stage2.sh pager_h23_isa 8190 "6bdbc26_1 6bdbc26_2 6bdbc26_3"
# 設定: llama.cpp 808d1fe、Qwen3.5-4B Q4_K_M、-t 2、--cache-ram 1024、32K、温度 0、公式の指示文。dev だけ (test は回さない)。
# 続きから回る (aw_arm.py は済んだ用事を飛ばす)。結果は ~/w/aw-out/e13/<腕>.jsonl、変換・書き直しの数字は <腕>.e13log.jsonl
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
ARM=$1; PORT=$2; IDS=$3; TEMP=${4:-0}
export BENCH_LLAMA_SERVER=$HOME/w/llama-808/build/bin/llama-server BENCH_THREADS=${BENCH_THREADS:-2} BENCH_ENGINE_ARGS="--cache-ram 1024"
export BENCH_APPWORLD_DIR=$HOME/w/appworld APPWORLD_ROOT=$HOME/w/appworld
export BENCH_APPWORLD_PROMPT=$HOME/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
mkdir -p ~/w/aw-out/e13
E13_DEBUG=$HOME/w/aw-out/e13/$ARM.debug.txt E13_LOG=~/w/aw-out/e13/$ARM.e13log.jsonl timeout ${TIMEOUT_MIN:-110}m python3 "$HERE/../../bench/aw_arm.py" --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf \
  --variant "$ARM" --split dev --limit 12 --ids $IDS --port "$PORT" --temperature "$TEMP" --seed 100 \
  --experiment "e13_$ARM" --steps-out ~/w/aw-out/e13/$ARM.steps.jsonl --out ~/w/aw-out/e13/$ARM.jsonl
