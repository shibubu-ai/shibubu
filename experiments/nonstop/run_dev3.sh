#!/bin/bash
# 文脈の幅の 2 条件 (32K と 12K) で、(a) 何もしない と (b) A15 + R17 (8 割で 1 回短くする)。spec の P17 の依頼。
# 台の起動の設定が変わるので、run_dev.sh と run_dev2.sh が済んでから、keepalive3.sh で回す。CTX を席の幅にする。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/runs}
PROMPT=${PROMPT:-appworld-repo/experiments/prompts/react_code_agent/instructions.txt}
CTX=${CTX:-32768}
ENGINE="llama.cpp 808d1fe llama-server -t 4 -c $((CTX*3)) --parallel 3 --cache-ram 0 --jinja --reasoning off (席 $CTX); Qwen3.5-4B-Q4_K_M; CPU 4 cores"
arm() {
  name=$1; parts=$2; shift 2
  [ -f "$OUT/$name/done" ] && return
  python "$HERE/nonstop.py" run --split dev --every 3 --limit 6 --parts "$parts" --prompt-file "$PROMPT" \
     --state "$OUT/$name" --experiment "ns_$name" --engine-note "$ENGINE" --ctx "$CTX" "$@" && touch "$OUT/$name/done"
}
if [ "$CTX" = 32768 ]; then
  arm a1_a15_r17_c32k A1,A15,R17   # (a) 32K は runs/a1 をそのまま使う (同じ設定)
else
  # (a) 12K は spec が回す (重ならないように)
  arm a1_a15_r17_c${CTX} A1,A15,R17
fi
