#!/bin/sh
# 4090 の日: ランタイムの計測を回しながら eBPF で層の内訳を取り、表にする。
# 使い方: MURASAKI_LLAMA_SERVER=... MURASAKI_MODEL=... sh run.sh   (sudo と bpftrace が要る。環境変数は runtime/bench.py と同じ)
set -e
HERE=$(cd "$(dirname "$0")" && pwd)
REPO=$(cd "$HERE/../.." && pwd)
MODEL=${MURASAKI_MODEL:?MURASAKI_MODEL}
sudo bpftrace "$HERE/layers.bt" > "$HERE/layers.txt" 2>"$HERE/layers.err" &
BT=$!
sleep 5   # 取り付けを待つ
python3 "$REPO/runtime/bench.py" || true
sudo kill -INT $BT; wait $BT || true
python3 "$HERE/split.py" --bench "$REPO/runtime/last_bench.json" --ebpf "$HERE/layers.txt" --calls 20 --note "gpu-day $(basename "$MODEL")"
