#!/bin/bash
# PLAN.md の腕を順に回す。追跡されるコマンドの 2 時間の上限の前 (100 分) で新しい腕を始めるのをやめる。
# 止められても、もう 1 回 queue.sh を流せば、済んだ腕と用事は飛ばし、返事の記録から続きを回す。
HERE=$(cd "$(dirname "$0")" && pwd)
C=/root/w/llm-cache
H="For list APIs, always read every page (page_index 0, 1, 2, ...) until a page comes back empty."
T0=$(date +%s)
run() { [ $(( $(date +%s) - T0 )) -gt 6000 ] && { echo "time budget reached before $1"; exit 3; }; "$HERE/arm.sh" "$@"; }
# spec 2 (SPEC 0.7.1): A16 は上限まで回った 50e1ac9_1 だけ。A16 は毎往復の出力に 1 行足すので、記録から返せるのは 1 往復目だけ
run a6_h11gate A1,H11 --cache-dir $C
run p_a16 A1,H11,A16 --ids 50e1ac9_1 --cache-dir $C
echo ALL_DONE
