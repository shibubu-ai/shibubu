#!/bin/sh
# 会話ごとに専門家の選ばれ方を記録する。 run_trace.sh MODEL CORPUS_DIR OUT_DIR
M=$1; C=$2; O=$3; mkdir -p $O
BIN=${MOE_TRACE:-/home/user/llama.cpp/build/bin/llama-moe-trace}
for f in $C/*.txt; do
  n=$(basename $f .txt); [ -f $O/$n.json ] && continue
  TRACE_NORM=1 $BIN -m $M -f $f --out $O/$n -c 4096 -b 512 -ub 512 -t 4 -ngl 0 -nr > $O/$n.log 2>&1 || echo "fail $n"
  cat $O/$n.json
done
