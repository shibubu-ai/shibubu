#!/bin/bash
# 腕を 1 つだけ回す (追跡される 1 つのコマンドの中で、モデルの台の起動と見張りも行う)。
#   arm.sh <名前> <腕> [nonstop.py の追加の引数...]     例: arm.sh a1_a2_delay A1,A2 --concurrency 2 --tool-L 20 --tool-C 20
# 用事の束は既定で dev の 6 件 (--every 3 --limit 6)。--ids を渡せば差し替わる。結果のある用事は飛ばして続きから回す。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/runs}
CTX=${CTX:-32768}
name=$1; parts=$2; shift 2
[ -f "$OUT/$name/done" ] && { echo "already done: $name"; exit 0; }
up() { curl -sf localhost:8099/health >/dev/null; }
start_server() {
  echo "$(date -u +%FT%TZ) start llama-server ctx=$CTX" >> ~/w/keepalive.log
  ~/w/llama.cpp/build/bin/llama-server -m ~/w/models/Qwen3.5-4B-Q4_K_M.gguf -t 4 -c $((CTX * 3)) --parallel 3 --cache-ram 0 \
     --jinja --reasoning off --port 8099 --no-webui >> ~/w/server.log 2>&1 &
  for i in $(seq 120); do up && return; sleep 1; done
}
up || start_server
( while true; do sleep 10; up || { sleep 5; up || start_server; }; done ) &
WATCH=$!
cd ~/w/appworld && . venv/bin/activate
ENGINE="llama.cpp 808d1fe llama-server -t 4 -c $((CTX * 3)) --parallel 3 --cache-ram 0 --jinja --reasoning off (席 $CTX); Qwen3.5-4B-Q4_K_M; CPU 4 cores"
SEL="--every 3 --limit 6"
case " $* " in *" --ids "*) SEL="";; esac
python "$HERE/nonstop.py" run --split dev $SEL --parts "$parts" \
   --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt \
   --state "$OUT/$name" --experiment "ns_$name" --engine-note "$ENGINE" --ctx "$CTX" "$@" && touch "$OUT/$name/done"
kill $WATCH
pkill -f llama-server
