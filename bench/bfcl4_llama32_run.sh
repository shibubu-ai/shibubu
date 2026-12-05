#!/bin/bash
# 使い方: bfcl4_llama32_run.sh <腕: plain|guided_seam2> <区分> [ids の json か -]
# Llama-3.2-3B-Instruct Q4_K_M を llama-server (808d1fe) の chat テンプレートで回し、採点は公式の bfcl evaluate。続きから回る。
# 結果の置き場: $OUT (既定 ~/w/bfclv4/run/llama32_<腕>)。2 時間の上限に収まる区切りは呼ぶ側で決める。
set -u
ARM=$1; CAT=$2; IDS=${3:--}
M=${M:-$HOME/w/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf}
cd ~/w/bfclv4/run && . ../venv/bin/activate
export BFCL_PROJECT_ROOT=${OUT:-$PWD/llama32_$ARM} OPENAI_API_KEY=none
mkdir -p $BFCL_PROJECT_ROOT
if [ "$IDS" = "-" ]; then GENARGS="--test-category $CAT"; else cp $IDS $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json; GENARGS="--run-ids"; fi
SRV=~/w/llama.cpp/build/bin/llama-server
if [ "$ARM" = plain ]; then
  $SRV -m $M -t 4 -c ${CTX:-16384} --parallel 1 --jinja --cache-ram 1024 --port 8099 --no-webui > $BFCL_PROJECT_ROOT/server_$CAT.log 2>&1 &
  PID=$!; export OPENAI_BASE_URL=http://127.0.0.1:8099/v1
  until curl -sf localhost:8099/health >/dev/null; do sleep 2; done
else
  GUIDED_OPENAI_LOG=$BFCL_PROJECT_ROOT/proxy_$CAT.log python3 ${MURASAKI:-$HOME/murasaki}/bench/guided_openai.py $M --variant $ARM --port 8098 --engine-port 8191 > $BFCL_PROJECT_ROOT/proxy_$CAT.out 2>&1 &
  PID=$!; export OPENAI_BASE_URL=http://127.0.0.1:8098/v1
  until grep -q ready $BFCL_PROJECT_ROOT/proxy_$CAT.out; do sleep 2; done
fi
bfcl generate --model openbmb/MiniCPM-SALA-FC $GENARGS --num-threads 1 --result-dir $BFCL_PROJECT_ROOT/result > $BFCL_PROJECT_ROOT/gen_$CAT.log 2>&1
bfcl evaluate --model openbmb/MiniCPM-SALA-FC --test-category $CAT --result-dir $BFCL_PROJECT_ROOT/result --score-dir $BFCL_PROJECT_ROOT/score --partial-eval > $BFCL_PROJECT_ROOT/eval_$CAT.log 2>&1
pkill -P $PID 2>/dev/null; kill $PID 2>/dev/null; pkill -f "port 8191"; pkill -f "port 8099"
echo DONE $ARM $CAT
