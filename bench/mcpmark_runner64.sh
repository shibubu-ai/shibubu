#!/bin/bash
# runner 64: MCPMark の基準 (plain) を tune の 5 件ずつ。使い方: bench/mcpmark_runner64.sh <filesystem|postgres> <tasks,...> <note>
# 箱: 4 コア。推論 -t 4 (全コア)、道具と判定も同じコアを使う (推論と交互に動くだけ)
export BENCH_THREADS=4 BENCH_ENGINE_ARGS="--cache-ram 1024" MCPM_INFER_CORES=0-3 MCPM_TOOL_CORES=0-3 MCPM_PORT=8290
export LD_LIBRARY_PATH=/opt/pgw/pixeltable_pgserver/pginstall18/lib:/opt/pgw/pixeltable_pgserver.libs
export PATH=/opt/pgw/pixeltable_pgserver/pginstall18/bin:$PATH
cd "$(dirname "$0")/.."
exec python3 bench/mcpmark_run.py --model ~/w/models/Qwen3.5-4B-Q4_K_M.gguf --server "$1" --tasks "$2" --arms "${ARMS:-plain}" --difficulty "${DIFF:-easy}" --max-turns "${MAXTURNS:-30}" --note "$3"
