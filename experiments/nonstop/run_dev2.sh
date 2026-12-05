#!/bin/bash
# run_dev.sh の後に回す腕 (spec の追加の依頼): H11 の門を通しで、A7 の「何でも選ぶ」版。
set -u
HERE=$(cd "$(dirname "$0")" && pwd)
OUT=${OUT:-$HERE/runs}
PROMPT=${PROMPT:-appworld-repo/experiments/prompts/react_code_agent/instructions.txt}
ENGINE=${ENGINE:-"llama.cpp 808d1fe llama-server -t 4 -c 98304 --parallel 3 --cache-ram 0 --jinja --reasoning off; Qwen3.5-4B-Q4_K_M; CPU 4 cores"}
arm() {
  name=$1; parts=$2; shift 2
  [ -f "$OUT/$name/done" ] && return
  python "$HERE/nonstop.py" run --split dev --every 3 --limit 6 --parts "$parts" --prompt-file "$PROMPT" \
     --state "$OUT/$name" --experiment "ns_$name" --engine-note "$ENGINE" "$@" && touch "$OUT/$name/done"
}
arm a1_h11gate A1,H11
# A17 の実際のモデルでの確かめ (SPEC 14.8): 同じ場面の 3 変形を 1 つの目的にする。台本の人の直しは決まった文
HINT="For list APIs, always read every page (page_index 0, 1, 2, ...) until a page comes back empty."
arm17() { name=$1; shift; [ -f "$OUT/$name/done" ] && return
  python "$HERE/nonstop.py" run --split dev --parts A1 --prompt-file "$PROMPT" --state "$OUT/$name" --experiment "ns_$name" \
     --engine-note "$ENGINE" "$@" && touch "$OUT/$name/done"; }
arm17 a17_plain --ids 530b157_1 530b157_2 530b157_3
arm17 a17_hint --ids 530b157_2 530b157_3 --hint "$HINT"
arm a1_a2_a7free_delay A1,A2,A7 --concurrency 2 --tool-L 20 --tool-C 20 --a7-mode free
# spec の A15、A16 (PR #107)。どちらも H11 の門と組で測る (早く切り上げて誤申告が増えないかを見るため)
arm a1_h11_a15 A1,H11,A15
arm a1_h11_a16 A1,H11,A16
