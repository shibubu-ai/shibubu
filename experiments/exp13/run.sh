#!/bin/sh
# 実験 13: 専門家の並べ方 (GGUF の 3 か所 / 連続した 1 塊) × 読み方 (page cache を通す / O_DIRECT) × 同時に出す読みの数 (1 / 8) × RAM の枠
# 振り分けは実験 8 の記録 (Qwen3-30B-A3B、エージェントの長い会話 dev)。最初の 1,000 トークンで枠を埋め、続く 300 トークン (枠 0 のときは 30) を測る。
# 使い方: run.sh BIN MODEL TRACE OUT
BIN=$1; M=$2; T=$3; O=$4; mkdir -p $(dirname $O)
for cache in 0 6000 11000; do
  for qd in 1 8; do
    for direct in 0 1; do
      for lay in gguf packed; do
        sync; echo 3 > /proc/sys/vm/drop_caches
        n=300; [ $cache = 0 ] && n=30
        $BIN $M $T $n $lay $direct $qd $cache 1000 >> $O
      done
    done
  done
done
