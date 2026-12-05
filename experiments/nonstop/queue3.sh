#!/bin/bash
# PLAN.md の腕を順に回す。追跡されるコマンドの 2 時間の上限の前 (100 分) で新しい腕を始めるのをやめる。
# 止められても、もう 1 回 queue.sh を流せば、済んだ腕と用事は飛ばし、返事の記録から続きを回す。
HERE=$(cd "$(dirname "$0")" && pwd)
C=/root/w/llm-cache
H="For list APIs, always read every page (page_index 0, 1, 2, ...) until a page comes back empty."
T0=$(date +%s)
run() { [ $(( $(date +%s) - T0 )) -gt 6000 ] && { echo "time budget reached before $1"; exit 3; }; "$HERE/arm.sh" "$@"; }
run a6_h17gate A1,H11 --gate-kind h17 --cache-dir $C
echo ALL_DONE
