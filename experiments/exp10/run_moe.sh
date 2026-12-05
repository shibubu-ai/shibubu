#!/bin/sh
# 実験 10: llama.cpp の専門家キャッシュに足した 2 つの手 (使われ方の保存、次の層の先読み) を、
# このクラウドでは GPU の代わりのソフトウェア Vulkan (llvmpipe) と OLMoE-1B-7B Q8_0 で確かめた (速さは意味がない)。4090 の日は CUDA で同じものを回す (MIB=8000 など)。
# 見るのは、出力が変わらないこと (md5) と、キャッシュの的中率・先読みの当たり率 (エンジンの実際の値)。
# 使い方: run_moe.sh LLAMA_BIN_DIR MODEL OUT_DIR
B=$1; M=$2; O=$3; mkdir -p $O
export GGML_VK_VISIBLE_DEVICES=0
PA="Write a short Python function that reads a JSON file and prints every key."
PB="You are an agent. Call the tools to find every unpaid invoice in the mailbox, reply to each sender, and add a reminder to the calendar. First, search the mailbox."
N=64; MIB=${MIB:-360}
run() { # name prompt envs...
  name=$1; p=$2; shift 2
  env "$@" timeout 3600 $B/llama-completion -m $M -p "$p" -n $N --temp 0 -no-cnv -fit off -c 1024 -v -ngl 99 --n-cpu-moe 99 $EXTRA > $O/$name.out 2> $O/$name.err
  h=$(md5sum < $O/$name.out | cut -c1-8)
  st=$(grep -E "llama_moe_cache: (ubatch <= 8|prefetch:|filled)" $O/$name.err | sed 's/^[0-9.]* I llama_moe_cache: //' | tr '\n' ' ')
  echo "$name md5=$h $st" | tee -a $O/summary.txt
}
: > $O/summary.txt
EXTRA="" run B_host "$PB" X=1
EXTRA="--moe-cache-mib $MIB" run B_cold "$PB" X=1
rm -f $O/state.bin
EXTRA="--moe-cache-mib $MIB" run A_save "$PA" LLAMA_MOE_CACHE_STATE=$O/state.bin
cp $O/state.bin $O/state_after_A.bin
EXTRA="--moe-cache-mib $MIB" run B_warm "$PB" LLAMA_MOE_CACHE_STATE=$O/state.bin
cp $O/state_after_A.bin $O/state.bin
EXTRA="--moe-cache-mib $MIB" run B_cold_pf "$PB" LLAMA_MOE_CACHE_PREFETCH=2
EXTRA="--moe-cache-mib $MIB" run B_warm_pf "$PB" LLAMA_MOE_CACHE_STATE=$O/state.bin LLAMA_MOE_CACHE_PREFETCH=2
cp $O/state_after_A.bin $O/state.bin
EXTRA="--moe-cache-mib $MIB --moe-cache-cpu-share 0.5" run B_cold_cpu50 "$PB" X=1
EXTRA="--moe-cache-mib $MIB --moe-cache-cpu-share 0.5" run B_warm_pf_cpu50 "$PB" LLAMA_MOE_CACHE_STATE=$O/state.bin LLAMA_MOE_CACHE_PREFETCH=2
