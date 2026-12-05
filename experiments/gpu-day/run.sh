#!/usr/bin/env bash
# 4090 が届いた日の計測。README.md の 1〜9 を順に回す。
# 使い方: bash experiments/gpu-day/run.sh [作業フォルダ (既定 ~/murasaki-gpu)]
set -u
REPO=$(cd "$(dirname "$0")/../.." && pwd)
W=${1:-$HOME/murasaki-gpu}
OUT=$REPO/experiments/gpu-day/results/$(date +%Y%m%d-%H%M)
mkdir -p "$W/models" "$OUT"
log() { echo "== $*" | tee -a "$OUT/log.txt"; }

log "1. GPU とドライバ"
nvidia-smi | tee "$OUT/nvidia-smi.txt"
nvidia-smi -q | grep -iE "Addressing|Driver Version|CUDA Version|Product Name|PCIe Generation|Link Width" -A1 | tee "$OUT/gpu-info.txt"

log "2. llama.cpp を CUDA つきで作る (計測 1〜7 と同じ版)"
if [ ! -d "$W/llama.cpp" ]; then git clone https://github.com/ggml-org/llama.cpp "$W/llama.cpp"; fi
(cd "$W/llama.cpp" && git fetch -q && git checkout -q 808d1fe && cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j --target llama-server llama-bench llama >/dev/null) 2>&1 | tail -5
L=$W/llama.cpp/build/bin

log "3. 転送速度 (固定メモリと普通のメモリ)"
if [ ! -d "$W/cuda-samples" ]; then git clone --depth 1 https://github.com/NVIDIA/cuda-samples "$W/cuda-samples"; fi
BT=$(find "$W/cuda-samples" -type d -name bandwidthTest | head -1)
if [ -n "$BT" ]; then
  (cd "$BT" && (cmake -B build >/dev/null 2>&1 && cmake --build build >/dev/null 2>&1) || make >/dev/null 2>&1)
  BIN=$(find "$BT" -type f -name bandwidthTest -perm -u+x | head -1)
  [ -n "$BIN" ] && { "$BIN" --memory=pinned; "$BIN" --memory=pageable; } 2>&1 | tee "$OUT/bandwidth.txt"
fi

log "4. モデルを落とす"
get() { [ -f "$W/models/$2" ] || curl -L --fail -o "$W/models/$2" "https://huggingface.co/$1/resolve/main/$2"; }
get Qwen/Qwen3-0.6B-GGUF Qwen3-0.6B-Q8_0.gguf
get Qwen/Qwen3-8B-GGUF Qwen3-8B-Q4_K_M.gguf
get Qwen/Qwen3-14B-GGUF Qwen3-14B-Q4_K_M.gguf
get unsloth/Qwen3.6-27B-GGUF Qwen3.6-27B-Q4_K_M.gguf
get unsloth/Qwen3.6-35B-A3B-GGUF Qwen3.6-35B-A3B-UD-Q4_K_M.gguf
get Qwen/Qwen3-30B-A3B-GGUF Qwen3-30B-A3B-Q4_K_M.gguf
get Qwen/Qwen3-Next-80B-A3B-Instruct-GGUF Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf

DENSE="Qwen3-0.6B-Q8_0 Qwen3-8B-Q4_K_M Qwen3-14B-Q4_K_M Qwen3.6-27B-Q4_K_M"

log "5. 読み込みと生成の速さ"
for m in $DENSE Qwen3-30B-A3B-Q4_K_M Qwen3.6-35B-A3B-UD-Q4_K_M; do
  "$L/llama-bench" -m "$W/models/$m.gguf" -ngl 99 -p 64,512,4096 -n 128 -o md 2>/dev/null | tee -a "$OUT/llama-bench.md"
done

log "6. ランタイム v0 と引数の書き写し"
for m in $DENSE; do
  export MURASAKI_LLAMA_SERVER=$L/llama-server MURASAKI_MODEL=$W/models/$m.gguf MURASAKI_ENGINE_ARGS="-ngl 99"
  python3 "$REPO/runtime/bench.py" 2>&1 | tee "$OUT/bench-$m.txt"
  cp "$REPO/runtime/last_bench.json" "$OUT/bench-$m.json"
  python3 "$REPO/runtime/bench_copy.py" 2>&1 | tee "$OUT/bench_copy-$m.txt"
  cp "$REPO/runtime/last_bench_copy.json" "$OUT/bench_copy-$m.json"
done

log "7. 結果を KV で差し込む"
E7=$REPO/experiments/exp7
gcc -O2 -o "$W/kvsplice" "$E7/kvsplice.c" -I"$W/llama.cpp/include" -I"$W/llama.cpp/ggml/include" -L"$L" -lllama -Wl,-rpath,"$L" -Wno-deprecated-declarations -Wno-unused-result
for m in $DENSE; do
  for t in long0 long1 long2; do
    (cd "$E7" && N_GPU_LAYERS=99 "$W/kvsplice" "$W/models/$m.gguf" prefix.txt doc_$t.txt q_$t.txt > "$OUT/kv-$m-$t.jsonl" 2>/dev/null)
  done
done

log "8. MoE の専門家を RAM に置く"
for n in 0 12 24 36 48; do
  "$L/llama-bench" -m "$W/models/Qwen3-30B-A3B-Q4_K_M.gguf" -ngl 99 -ncmoe $n -p 512 -n 128 -o md 2>/dev/null | tee -a "$OUT/moe-30b.md"
done
for n in 32 40 48; do
  "$L/llama-bench" -m "$W/models/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf" -ngl 99 -ncmoe $n -p 512 -n 64 -o md 2>&1 | tail -4 | tee -a "$OUT/moe-80b.md"
done

log "9. 公開ベンチマークと並べる"
# 9a. 道具呼び出し: BFCL v3 の simple / multiple / irrelevance / live_simple を全問。JSON (今のやり方) と murasaki の短い形式
B=https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main
mkdir -p "$W/bfcl"
for c in simple multiple irrelevance live_simple; do
  [ -f "$W/bfcl/q_$c.json" ] || curl -sL --fail -o "$W/bfcl/q_$c.json" "$B/BFCL_v3_$c.json"
  [ "$c" = irrelevance ] || [ -f "$W/bfcl/a_$c.json" ] || curl -sL --fail -o "$W/bfcl/a_$c.json" "$B/possible_answer/BFCL_v3_$c.json"
done
for m in $DENSE; do
  MURASAKI_LLAMA_SERVER=$L/llama-server MURASAKI_MODEL=$W/models/$m.gguf MURASAKI_ENGINE_ARGS="-ngl 99" OUT="$OUT/bfcl-$m.json" \
    python3 "$REPO/runtime/bench_bfcl.py" "$W/bfcl" simple multiple irrelevance live_simple 2>&1 | tee "$OUT/bfcl-$m.txt"
done
# 9b. 速さ: llama.cpp の公開の比較表でよく使われる Llama 2 7B Q4_0 で、同じ指標 (pp512, tg128) を出す
get TheBloke/Llama-2-7B-GGUF llama-2-7b.Q4_0.gguf
"$L/llama-bench" -m "$W/models/llama-2-7b.Q4_0.gguf" -ngl 99 -fa 0,1 -p 512 -n 128 -o md 2>/dev/null | tee "$OUT/llama2-7b-public.md"
log "10. 共通の計測台 (bench/): 全試作を同じ公開課題で plain と比べる"
export BENCH_LLAMA_SERVER=$L/llama-server BENCH_ENGINE_ARGS="-ngl 99" BENCH_DATA=$W/data
VARS=$(ls "$REPO/bench/variants" | grep -v -e __ -e plain -e '^moe_' | sed 's/\.py$//' | paste -sd, -)
for m in Qwen3-0.6B-Q8_0 Qwen3-8B-Q4_K_M Qwen3-14B-Q4_K_M Qwen3.6-27B-Q4_K_M; do
  python3 "$REPO/bench/run.py" --model "$W/models/$m.gguf" --bench bfcl --variants "$VARS" --note "gpu-day" 2>&1 | tee -a "$OUT/bench-bfcl.txt"
  python3 "$REPO/bench/run.py" --model "$W/models/$m.gguf" --bench longqa --variants "$VARS" --limit 100 --note "gpu-day" 2>&1 | tee -a "$OUT/bench-longqa.txt"
done
for m in Qwen3-30B-A3B-Q4_K_M Qwen3.6-35B-A3B-UD-Q4_K_M; do
  python3 "$REPO/bench/run.py" --model "$W/models/$m.gguf" --bench gen --variants "$VARS" --note "gpu-day" 2>&1 | tee -a "$OUT/bench-gen.txt"
done

log "11. 大きな MoE の置き場 (実験 8、README の「大きな MoE」の節)"
# 11a. 出力が同じか・速さ: Qwen3-Next-80B-A3B で plain (--n-cpu-moe で入る分だけ GPU) / 全部 CPU / GPU キャッシュ + CPU
M80=$W/models/Qwen3-Next-80B-A3B-Instruct-Q4_K_M.gguf
for mib in 8000 16000; do
  MOE_CACHE_MIB=$mib BENCH_ENGINE_ARGS="-ngl 99 --n-cpu-moe 30" \
    python3 "$REPO/bench/run.py" --model "$M80" --bench gen --variants moe_cpu,moe_cache --note "gpu-day moe-cache $mib" 2>&1 | tee -a "$OUT/bench-gen-80b.txt"
done
# 11b. 専門家の選ばれ方を記録し、模擬の予測 (先読みの当たり率、キャッシュの的中率) を実機の 80B で確かめる
E8=$REPO/experiments/exp8
mkdir -p "$W/llama.cpp/examples/moe-trace" && cp "$E8/moe_trace.cpp" "$W/llama.cpp/examples/moe-trace/" && \
  printf 'set(TARGET llama-moe-trace)\nadd_executable(${TARGET} moe_trace.cpp)\ntarget_link_libraries(${TARGET} PRIVATE llama-common llama ${CMAKE_THREAD_LIBS_INIT})\ntarget_compile_features(${TARGET} PRIVATE cxx_std_17)\n' > "$W/llama.cpp/examples/moe-trace/CMakeLists.txt" && \
  (grep -q moe-trace "$W/llama.cpp/examples/CMakeLists.txt" || echo 'add_subdirectory(moe-trace)' >> "$W/llama.cpp/examples/CMakeLists.txt") && \
  (cd "$W/llama.cpp" && cmake -B build >/dev/null && cmake --build build -j --target llama-moe-trace >/dev/null)
python3 "$E8/make_agent_long.py" "$E8/corpus"
MOE_TRACE=$L/llama-moe-trace sh "$E8/run_trace.sh" "$M80" "$E8/corpus" "$OUT/trace-80b"
# 11c. 成績: 80B の MoE (24GB + 32GB に置く) と 27B の密なモデルを同じ種目で並べる (SPEC 0 章の行 f)
BENCH_ENGINE_ARGS="-ngl 99 --n-cpu-moe 30" python3 "$REPO/bench/run.py" --model "$M80" --bench bfcl --variants plain --note "gpu-day 80B-MoE vs 27B" 2>&1 | tee -a "$OUT/bench-bfcl-80b.txt"
BENCH_ENGINE_ARGS="-ngl 99" python3 "$REPO/bench/run.py" --model "$W/models/Qwen3.6-27B-Q4_K_M.gguf" --bench bfcl --variants plain --note "gpu-day 80B-MoE vs 27B" 2>&1 | tee -a "$OUT/bench-bfcl-27b.txt"
# 11d. 実験 10 のパッチ (次の層の先読み、使われ方を残す) を当てた llama.cpp で、同じ 80B の速さと出力の一致を測る
E10=$REPO/experiments/exp10
LP=$W/llama.cpp-murasaki
if [ ! -d "$LP" ]; then git clone -q "$W/llama.cpp" "$LP"; fi
(cd "$LP" && git checkout -q 808d1fe && git apply --check "$E10/llama-moe-cache-murasaki.patch" 2>/dev/null && git apply "$E10/llama-moe-cache-murasaki.patch"; \
  cmake -B build -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release >/dev/null && cmake --build build -j --target llama-server llama-completion >/dev/null) 2>&1 | tail -3
for mib in 8000 16000; do
  rm -f "$W/moe-cache.state"
  MOE_CACHE_MIB=$mib MOE_CACHE_STATE="$W/moe-cache.state" BENCH_LLAMA_SERVER=$LP/build/bin/llama-server BENCH_ENGINE_ARGS="-ngl 99 --n-cpu-moe 30" \
    python3 "$REPO/bench/run.py" --model "$M80" --bench gen --variants moe_cache,moe_cache_pf --note "gpu-day moe-cache-pf $mib" 2>&1 | tee -a "$OUT/bench-gen-80b-pf.txt"
done
# 再起動をまたぐ効果と、キャッシュの的中率・先読みの当たり率 (エンジンの値)。別の依頼文で保存 → 読み込み
for mib in 8000 16000; do
  MIB=$mib sh "$E10/run_moe.sh" "$LP/build/bin" "$M80" "$OUT/moe-pf-80b-$mib"
done

log "12. 呼び出し 1 回を OS の層に分ける (SPEC 16 章、experiments/layer-split)"
if command -v bpftrace >/dev/null; then
  for m in $DENSE; do
    MURASAKI_LLAMA_SERVER=$L/llama-server MURASAKI_MODEL=$W/models/$m.gguf MURASAKI_ENGINE_ARGS="-ngl 99" \
      sh "$REPO/experiments/layer-split/run.sh" 2>&1 | tee "$OUT/layer-split-$m.txt"
  done
else
  log "bpftrace がないので層の内訳は飛ばす (apt install bpftrace)"
fi

python3 "$REPO/bench/report.py"

log "done: $OUT"
