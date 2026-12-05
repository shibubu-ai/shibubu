#!/bin/bash
# K14 の残り: 0.8B で 8 会話を回り持ち。engine は --cache-ram を絞る (64 / 128 MiB)、os は節目で保存。3 回目の後にサーバを立て直す。
S=/home/user/llama.cpp/build/bin/llama-server; K=/home/user/murasaki/experiments/exp12-kv; L=/tmp/claude-0/k14m; mkdir -p $L/slots
M=/home/user/models/Qwen3.5-0.8B-Q8_0.gguf
for cfg in "engine 64" "engine 128" "engine 1024" "os 0"; do
  set -- $cfg; mode=$1; cram=$2
  out=$K/k14m_${mode}_$cram.txt; grep -q '"mode"' $out 2>/dev/null && continue; : > $out
  X="--cache-ram $cram"; [ $mode = os ] && X="--cache-ram 0 --slot-save-path $L/slots"
  start="taskset -c 0,1 $S -m $M -c 16384 --parallel 1 --port 8098 -t 2 $X"
  echo "$start" > $L/start.sh
  bash $L/start.sh > $L/srv_${mode}_$cram.log 2>&1 &
  until curl -s localhost:8098/health | grep -q ok; do sleep 1; done
  export RESTART_CMD="pkill -x llama-server; sleep 1; (bash $L/start.sh >> $L/srv_${mode}_$cram.log 2>&1 &); until curl -s localhost:8098/health | grep -q ok; do sleep 1; done"
  echo "## Qwen3.5-0.8B $mode cache-ram=$cram (8 会話、5 回、3 回目の後に立て直し)" >> $out
  taskset -c 2,3 python3 $K/k14_many.py 8098 $mode 8 5 2 >> $out 2>&1
  grep -c "prompt cache\|cache state" $L/srv_${mode}_$cram.log >> /dev/null
  grep -iE "cache state:|prompt cache.*(limit|entries)" $L/srv_${mode}_$cram.log | tail -2 >> $out
  pkill -x llama-server; sleep 2
done
