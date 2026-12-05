#!/bin/sh
# 実験 12: 次の層の予想を軽くした形を、実験 11 と同じ条件 (30B-A3B 18.6GB を RAM 15GB で mmap、毎回冷えた状態) で比べる。
# 使い方: run.sh BIN MODEL PROMPT_DIR OUT [REPEATS]   結果は OUT/results.jsonl に追記 (続きから回せる)
BIN=$1; M=$2; P=$3; O=$4; R=${5:-2}; N=${N:-128}; mkdir -p $O
export LLAMA_MMAP_NO_PREFETCH=1
done_run() { grep -q "\"run\":\"$1\"" $O/results.jsonl 2>/dev/null; }
go() { # run_name prompt [env...]
  name=$1; pr=$2; shift 2
  done_run $name && return
  sync; echo 3 > /proc/sys/vm/drop_caches
  line=$(env "$@" $BIN -m $M -f $P/$pr.txt -n $N -t 4 -nr -c 2048 2>$O/$name.err)
  [ -n "$line" ] && echo "{\"run\":\"$name\",\"prompt\":\"$pr\",${line#\{}" >> $O/results.jsonl || echo "fail $name" >> $O/fail.txt
}
for r in $(seq 1 $R); do
  go B_none_$r        B PF_MODE=none
  go B_old_noadv_$r   B PF_MODE=next PF_NOADV=1                              # 実験 11 の形 (予想だけ)
  go B_fast_noadv_$r  B PF_MODE=next PF_NOADV=1 PF_WHERE=topk PF_FOLD=1      # 区切りを増やさない + 速い掛け算 (予想だけ)
  go B_fast_$r        B PF_MODE=next PF_WHERE=topk PF_FOLD=1                 # 同じで読み込みも頼む
  go B_prev_$r        B PF_MODE=next PF_PRED=prev                            # 前のトークンの選択を使う (計算なし)
done
# 生成中に SSD から実際に読んでいる量 (page fault と read_bytes)。読みがほとんどなければ、先読みで隠すものがない
go B_none_io_1 B PF_MODE=none
go B_cur_io_1  B PF_MODE=cur
# 軽い予想 + 読み込みの依頼を別スレッド (計算の流れが読み込みを待たない形)。何もしない回と交互に 3 回
for r in 1 2 3; do
  go B_none_x_$r      B PF_MODE=none
  go B_fastasync_$r   B PF_MODE=next PF_WHERE=topk PF_FOLD=1 PF_ASYNC=1
done
