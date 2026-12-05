#!/bin/sh
# spec の依頼: RAM 15GB に入らない Qwen3-30B-A3B (18.6GB) を SSD から mmap で動かし、AppWorld dev の 6 件 (--every 3) を 4B と同じ設定で回す
# 使い方: run30b.sh LIMIT   (--resume で用事ごとに追記、続きから)
. /home/user/work/appworld/venv/bin/activate
cd /home/user/work/appworld
export LLAMA_MMAP_NO_PREFETCH=1
/home/user/llama.cpp/build/bin/llama-server -m /home/user/models/Qwen3-30B-A3B-Q4_K_M.gguf -c 32768 --parallel 1 --jinja --reasoning off \
  -t 4 -nr -ctk q8_0 -ctv q8_0 --port 8099 > server30b.log 2>&1 &
SP=$!
trap "kill $SP" EXIT
for i in $(seq 1 120); do curl -s localhost:8099/health | grep -q ok && break; sleep 5; done
python3 /home/user/murasaki/experiments/person-yardstick/appworld_run.py --base-url http://127.0.0.1:8099/v1 --model qwen3-30b-a3b-q4_k_m \
  --split dev --ids ${IDS:-d4e9306_1} \
  --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt --max-steps 50 --max-tokens 1024 \
  --experiment q3_30b_a3b_react_dev --out q3_30b_a3b_react_dev.jsonl --steps-out q3_30b_a3b_react_dev.steps.jsonl --resume
