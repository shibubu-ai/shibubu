#!/bin/bash
# AppWorld test_normal を 8 台で分けて回す (SPEC 19.9、inbox-spec/TEST-normal-protocol.md)。
# 使い方: K=<余り 0〜7> bash bench/aw_test_normal_shard.sh
# id を文字の順に並べ、0 始まりの番号を 8 で割った余りが K の件を、1 件ごとに plain → pager_h23 の順で回す。
# 結果は合否と数字だけ (appworld_run.py の出力)。済んだ件は --resume で飛ばすので、流し直せば続きから。
cd "$(dirname "$0")/.."
: "${K:?K (余り) を指定}"
export APPWORLD_ROOT=~/w/appworld
export BENCH_LLAMA_SERVER=${BENCH_LLAMA_SERVER:-~/w/llama.cpp/build/bin/llama-server}
export BENCH_THREADS=${BENCH_THREADS:-4}
export BENCH_ENGINE_ARGS="--cache-ram 1024 --parallel 1"
export BENCH_APPWORLD_DIR=~/w/appworld
export BENCH_APPWORLD_PROMPT=~/w/appworld/appworld-repo/experiments/prompts/react_code_agent/instructions.txt
PY=~/w/appworld/venv/bin/python3
OUTDIR=${OUTDIR:-~/w/tn$K}
mkdir -p $OUTDIR
IDS=$(LC_ALL=C sort ~/w/appworld/data/datasets/test_normal.txt | awk -v k=$K 'NF && (NR-1)%8==k' | sed -n "${FROM:-1},${TO:-21}p")
for id in $IDS; do
  for v in plain pager_h23; do
    echo "$(date -u +%FT%TZ) start $id $v"
    $PY bench/aw_arm.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --variant $v --split test_normal --limit 168 \
       --ids $id --out $OUTDIR/$v.jsonl --cache-dir ~/w/llm-cache-tn$K-$v --experiment tn${K}_$v
  done
done
echo "$(date -u +%FT%TZ) all done"
