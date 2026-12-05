#!/bin/bash
# 2 時間の上限に収めるため、生成だけを <秒> で区切って回す (続きから回る)。使い方: bfcl4_chunk.sh plain S00 memory_kv - 4500
# 終わったか (全 id の結果が揃ったか) は gen.log の末尾と result の件数で見る。採点は bfcl4_run_shard.sh の evaluate 行と同じ。
set -u
ARM=$1; NAME=$2; CAT=$3; IDS=$4; SECS=$5
cd ~/w/bfclv4/run && . ../venv/bin/activate
export BFCL_PROJECT_ROOT=$PWD/shard_${ARM}_${NAME} OPENAI_API_KEY=none
export BENCH_GEN_TIMEOUT=${BENCH_GEN_TIMEOUT:-$([ "${CTX:-16384}" -ge 32768 ] && echo 3600 || echo 600)}  # long_context (CTX 65536) は 1 回の入力が約 29k トークンで読み込みに約 13 分かかる。既定 600 秒だと打ち切られて空の返事で 0 点になる (runner 29、2026-12-02)
mkdir -p $BFCL_PROJECT_ROOT
if [ "$IDS" = "-" ]; then GENARGS="--test-category $CAT"; else cp $IDS $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json; GENARGS="--run-ids"; fi
SRV=~/w/llama.cpp/build/bin/llama-server; M=~/w/models/Qwen3.5-4B-Q4_K_M.gguf
if [ "$ARM" = plain ]; then
export OPENAI_BASE_URL=http://127.0.0.1:8099/v1
pkill -f 'llama-server.*--port 8099'; sleep 3
$SRV -m $M -t 4 -c ${CTX:-16384} --parallel 1 --jinja --reasoning off --cache-ram 1024 --port 8099 --no-webui > $BFCL_PROJECT_ROOT/server.log 2>&1 &
PID=$!
until curl -sf localhost:8099/health >/dev/null; do kill -0 $PID 2>/dev/null || { echo SERVER_DIED >> $BFCL_PROJECT_ROOT/gen.log; exit 1; }; sleep 2; done
else
export OPENAI_BASE_URL=http://127.0.0.1:8098/v1
pkill -f guided_openai.py; pkill -f "port 8191"; sleep 3
GUIDED_OPENAI_LOG=$BFCL_PROJECT_ROOT/proxy.log python3 /home/user/murasaki/bench/guided_openai.py $M --variant $ARM --port 8098 --engine-port 8191 --ctx ${CTX:-16384} > $BFCL_PROJECT_ROOT/proxy.out 2>&1 &
PID=$!
until grep -q ready $BFCL_PROJECT_ROOT/proxy.out; do kill -0 $PID 2>/dev/null || { echo SERVER_DIED >> $BFCL_PROJECT_ROOT/gen.log; exit 1; }; sleep 2; done
fi
echo "CHUNK_START $(date -u +%FT%TZ)" >> $BFCL_PROJECT_ROOT/gen.log
timeout $SECS bfcl generate --model openbmb/MiniCPM-SALA-FC $GENARGS --num-threads 1 --result-dir $BFCL_PROJECT_ROOT/result >> $BFCL_PROJECT_ROOT/gen.log 2>&1
echo "CHUNK_END rc=$? $(date -u +%FT%TZ)" >> $BFCL_PROJECT_ROOT/gen.log
kill $PID 2>/dev/null; pkill -f 'port 8191'; wait $PID 2>/dev/null
find $BFCL_PROJECT_ROOT/result -name '*.json' | xargs wc -l
