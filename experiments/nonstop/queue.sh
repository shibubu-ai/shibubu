#!/bin/bash
# PLAN.md の腕を順に回す。追跡されるコマンドの 2 時間の上限の前 (100 分) で新しい腕を始めるのをやめる。
# 止められても、もう 1 回 queue.sh を流せば、済んだ腕と用事は飛ばし、返事の記録から続きを回す。
HERE=$(cd "$(dirname "$0")" && pwd)
C=/root/w/llm-cache
H="For list APIs, always read every page (page_index 0, 1, 2, ...) until a page comes back empty."
T0=$(date +%s)
run() { [ $(( $(date +%s) - T0 )) -gt 6000 ] && { echo "time budget reached before $1"; exit 3; }; "$HERE/arm.sh" "$@"; }
run p_h11gate A1,H11 --ids fac291d_1 d4e9306_1 --cache-dir $C
run p_a15 A1,H11,A15 --ids 50e1ac9_1 --cache-dir $C
CTX=12288 run p_r17_c12k A1,A15,R17 --ids 530b157_1 4ec8de5_1 --cache-dir $C --cache-tag qwen35-4b-q4km-808d1fe-c12288
echo ALL_DONE
