#!/bin/bash
# 使い方: bfcl4_llama32_official.sh <区分> [ids の json か -]   (腕名 S-llama-official)
# 公式の LlamaHandler (meta-llama/Llama-3.2-3B-Instruct-FC) をそのまま使い、llama-server (808d1fe) の /v1/completions に
# 公式が組む文章プロンプトを渡す。返事の文字列は公式の decode_ast で読み、採点は公式の bfcl evaluate。
# tools 直渡し版 (bfcl4_llama32_run.sh plain) は llama.cpp の解析が呼び出しを 1 つしか返さず、parallel 系が 0 になる別の書式。
# 注意: ids の json は {"区分": [id, ...]} の形。トークナイザは ungated の unsloth ミラー (トークン数の数えにだけ使う)。
set -u
CAT=$1; IDS=${2:--}
M=${M:-$HOME/w/models/Llama-3.2-3B-Instruct-Q4_K_M.gguf}
cd ~/w/bfclv4/run && . ../venv/bin/activate
export BFCL_PROJECT_ROOT=${OUT:-$PWD/llama32_official} OPENAI_API_KEY=none
export REMOTE_OPENAI_BASE_URL=http://127.0.0.1:8099/v1 REMOTE_OPENAI_TOKENIZER_PATH=unsloth/Llama-3.2-3B-Instruct
mkdir -p $BFCL_PROJECT_ROOT
if [ "$IDS" = "-" ]; then GENARGS="--test-category $CAT"; else cp $IDS $BFCL_PROJECT_ROOT/test_case_ids_to_generate.json; GENARGS="--run-ids"; fi
SRV=~/w/llama.cpp/build/bin/llama-server
$SRV -m $M -t 4 -c ${CTX:-16384} --parallel 1 --jinja --cache-ram 1024 --port 8099 --no-webui > $BFCL_PROJECT_ROOT/server_$CAT.log 2>&1 &
PID=$!
until curl -sf localhost:8099/health >/dev/null; do sleep 2; done
MODEL=meta-llama/Llama-3.2-3B-Instruct-FC
bfcl generate --model $MODEL $GENARGS --skip-server-setup --num-threads 1 --result-dir $BFCL_PROJECT_ROOT/result > $BFCL_PROJECT_ROOT/gen_$CAT.log 2>&1
bfcl evaluate --model $MODEL --test-category $CAT --result-dir $BFCL_PROJECT_ROOT/result --score-dir $BFCL_PROJECT_ROOT/score --partial-eval > $BFCL_PROJECT_ROOT/eval_$CAT.log 2>&1
kill $PID 2>/dev/null; pkill -f "port 8099"
echo DONE official $CAT
