#!/bin/bash
# 使い方: run_shard.sh <腕: plain|guided_seam2> <枚の名前> <区分> <idsファイル(json)>   続きから回る
# 環境変数で上書き可: BENCH_LLAMA_SERVER, BENCH_MODEL, BENCH_ENGINE_ARGS (GPU: "-ngl 99"),
#                     BENCH_THREADS (既定 4), CTX (既定 16384), BFCL_RUN_DIR, BFCL_VENV
set -u
ARM=$1; NAME=$2; CAT=$3; IDS=$4
SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
if [ "$IDS" != "-" ] && [ -f "$IDS" ]; then
  IDS="$(cd "$(dirname "$IDS")" && pwd)/$(basename "$IDS")"
fi
RUN_DIR="${BFCL_RUN_DIR:-$HOME/w/bfclv4/run}"
VENV_DIR="${BFCL_VENV:-$HOME/w/bfclv4/venv}"
mkdir -p "$RUN_DIR" && cd "$RUN_DIR"
if [ -n "$VENV_DIR" ] && [ -f "$VENV_DIR/bin/activate" ]; then
  . "$VENV_DIR/bin/activate"
fi
export BFCL_PROJECT_ROOT=$PWD/shard_${ARM}_${NAME} OPENAI_API_KEY=none
export BENCH_GEN_TIMEOUT=${BENCH_GEN_TIMEOUT:-$([ "${CTX:-16384}" -ge 32768 ] && echo 3600 || echo 600)}  # long_context (CTX 65536) は 1 回の入力が約 29k トークンで読み込みに約 13 分かかる。既定 600 秒だと打ち切られて空の返事で 0 点になる (runner 29、2026-12-02)
mkdir -p "$BFCL_PROJECT_ROOT"
if [ "$IDS" = "-" ]; then GENARGS="--test-category $CAT"; else cp "$IDS" "$BFCL_PROJECT_ROOT/test_case_ids_to_generate.json"; GENARGS="--run-ids"; fi
SRV="${BENCH_LLAMA_SERVER:-$HOME/w/llama.cpp/build/bin/llama-server}"
M="${BENCH_MODEL:-$HOME/w/models/Qwen3.5-4B-Q4_K_M.gguf}"
THREADS="${BENCH_THREADS:-4}"
# shellcheck disable=SC2206
EXTRA_ARGS=(${BENCH_ENGINE_ARGS:-})
if [ "$ARM" = plain ]; then
  "$SRV" -m "$M" -t "$THREADS" -c "${CTX:-16384}" --parallel 1 --jinja --reasoning off --cache-ram 1024 --port 8099 --no-webui "${EXTRA_ARGS[@]}" > "$BFCL_PROJECT_ROOT/server.log" 2>&1 &
  PID=$!
  until curl -sf localhost:8099/health >/dev/null; do sleep 2; done
  if [ "${BFCL_MARGIN:-0}" = "1" ]; then
    python3 "$SCRIPT_DIR/bfcl_margin.py" --port 8098 --upstream http://127.0.0.1:8099/v1 --out "$BFCL_PROJECT_ROOT/margin.jsonl" > "$BFCL_PROJECT_ROOT/margin_proxy.out" 2>&1 &
    MPID=$!
    export OPENAI_BASE_URL=http://127.0.0.1:8098/v1
    until grep -q ready "$BFCL_PROJECT_ROOT/margin_proxy.out"; do sleep 1; done
  else
    export OPENAI_BASE_URL=http://127.0.0.1:8099/v1
  fi
else
  GUIDED_OPENAI_LOG="$BFCL_PROJECT_ROOT/proxy.log" python3 "$SCRIPT_DIR/guided_openai.py" "$M" --variant "$ARM" --port 8098 --engine-port 8191 --ctx "${CTX:-16384}" > "$BFCL_PROJECT_ROOT/proxy.out" 2>&1 &
  PID=$!; export OPENAI_BASE_URL=http://127.0.0.1:8098/v1
  until grep -q ready "$BFCL_PROJECT_ROOT/proxy.out"; do sleep 2; done
fi
bfcl generate --model openbmb/MiniCPM-SALA-FC $GENARGS --num-threads 1 --result-dir "$BFCL_PROJECT_ROOT/result" > "$BFCL_PROJECT_ROOT/gen.log" 2>&1
bfcl evaluate --model openbmb/MiniCPM-SALA-FC --test-category "$CAT" --result-dir "$BFCL_PROJECT_ROOT/result" --score-dir "$BFCL_PROJECT_ROOT/score" --partial-eval > "$BFCL_PROJECT_ROOT/eval.log" 2>&1
pkill -P $PID 2>/dev/null; kill $PID 2>/dev/null; [ -n "${MPID:-}" ] && kill $MPID 2>/dev/null; pkill -f "port 8191"; pkill -f "port 8099"
echo SHARD_DONE $ARM $NAME
