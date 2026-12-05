#!/bin/sh
# 実験 11: RAM (15GB) に入りきらない Qwen3-30B-A3B Q4_K_M (18.6GB) を mmap で動かし、専門家の先読みで生成が速くなるかを測る。
# 回ごとに page cache を捨てて (drop_caches) 冷えた状態から始める。結果は OUT/results.jsonl に 1 回 1 行で追記し、続きから回せる。
# 使い方: run.sh BIN MODEL PROMPT_DIR OUT [REPEATS]
BIN=$1; M=$2; P=$3; O=$4; R=${5:-2}; N=${N:-128}; mkdir -p $O
export LLAMA_MMAP_NO_PREFETCH=1   # 読み込み時に全体を読む MAP_POPULATE を止める (18.6GB > RAM で 9 分かかるため。どの回も同じ)
done_run() { grep -q "\"run\":\"$1\"" $O/results.jsonl 2>/dev/null; }
go() { # run_name mode prompt [env...]
  name=$1; mode=$2; pr=$3; shift 3
  done_run $name && return
  sync; echo 3 > /proc/sys/vm/drop_caches
  line=$(env PF_MODE=$mode "$@" $BIN -m $M -f $P/$pr.txt -n $N -t 4 -nr -c 2048 2>$O/$name.err)
  [ -n "$line" ] && echo "{\"run\":\"$name\",\"prompt\":\"$pr\",${line#\{}" >> $O/results.jsonl || echo "fail $name" >> $O/fail.txt
}
go dev_A none A PF_SAVE=$O/counts_A.bin
for r in $(seq 1 $R); do
  for mode in none cur next warm warmnext; do
    go B_${mode}_$r $mode B PF_COUNTS=$O/counts_A.bin PF_WARM_MB=${WARM_MB:-6000}
  done
done
# 追加 (次の層の先読みが遅くなったので原因を分ける): 予測だけして読み込みは頼まない回 / 読み込みの依頼を別のスレッドに回す回
for r in $(seq 1 $R); do
  go B_nextnoadv_$r next B PF_NOADV=1
  go B_nextasync_$r next B PF_ASYNC=1
done
