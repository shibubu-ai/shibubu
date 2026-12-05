#!/bin/bash
# MCP-3 の下見 (SPEC 15 章、queue.md #7): MCPMark easy の Postgres 2 件 (Filesystem 2 件は implementer 4 が PR #245 で plain 0/2、W1 0/2) を、
# Qwen3.5-4B (CPU、llama-server、考える欄なし) で、MCPMark 自身のエージェント (MCP 越しの plain) で回す。
# 落とす条件 (回す前に決めた): plain が 0/2 なら、CPU では床に張りつくとみて、残り 16 件と W1/W2 の腕は 4090 の日に回す。
# 用事の文面は出さない。結果は件数と時間だけを experiments/mcp3/README.md に書く。
set -u
# 用意: ~/w/mcpmark/repo/postgres_state/ に 5 つの .backup を curl で置く (Python の取得は 403 になる)
MM=${MM:-$HOME/w/mcpmark}; MODEL=${MODEL:-$HOME/w/models/Qwen3.5-4B-Q4_K_M.gguf}
SRV=${BENCH_LLAMA_SERVER:-$HOME/w/llama.cpp/build/bin/llama-server}; PORT=8300
pgrep dockerd >/dev/null || { dockerd >/tmp/claude-0/dockerd.log 2>&1 & sleep 8; }
docker rm -f mm-pg >/dev/null 2>&1; docker run -d --name mm-pg -e POSTGRES_PASSWORD=password -p 5432:5432 postgres:16 >/dev/null
$SRV -m $MODEL -c 32768 --parallel 1 --jinja --reasoning off --port $PORT -t 4 >/tmp/claude-0/mm-llama.log 2>&1 & LP=$!
for i in $(seq 60); do curl -s localhost:$PORT/health | grep -q ok && break; sleep 2; done
sleep 5
cd $MM/repo && . $MM/venv/bin/activate && export PATH=$MM/shim:$PATH  # postgres-mcp 0.3.0 は pglast 7.2.0 が配られていないので 7.25 と mcp<2 で入れた (shim/pipx)
M=openai/qwen3.5-4b-q4km
python -m pipeline --exp-name mcp3-pilot --mcp postgres --task-suite easy --tasks chinook/update_employee_info --models $M --k 1 --timeout 1800
python -m pipeline --exp-name mcp3-pilot --mcp postgres --task-suite easy --tasks lego/fix_data_inconsistencies --models $M --k 1 --timeout 1800
kill $LP; docker rm -f mm-pg >/dev/null 2>&1
echo PILOT_DONE
