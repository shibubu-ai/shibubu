#!/bin/bash
cd /home/user/aw; . venv/bin/activate
S=/home/user/llama.cpp/build/bin/llama-server
$S -m /home/user/models/Qwen3.5-4B-Q4_K_M.gguf -c 32768 --parallel 1 --jinja --reasoning off --port 8099 -t 4 > /tmp/claude-0/aw_srv_chat2.log 2>&1 &
SP=$!; until curl -s localhost:8099/health | grep -q ok; do sleep 2; done
timeout 2400 python3 aw_arms.py --arm chat --base-url http://127.0.0.1:8099/v1 --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt \
   --ids d4e9306_1 --experiment r12_chat2 --out r12_chat.jsonl --steps-out r12_chat.steps.jsonl --resume > /tmp/claude-0/aw_chat2.log 2>&1
kill $SP; wait $SP 2>/dev/null
# K14: 0.6B と 0.8B、3 通り
cd /home/user/murasaki/experiments/exp12-kv; mkdir -p /tmp/claude-0/slots
for m in Qwen3-0.6B-Q8_0 Qwen3.5-0.8B-Q8_0; do
  for mode in none engine os; do
    case $mode in none) X="--cache-ram 0";; engine) X="";; os) X="--cache-ram 0 --slot-save-path /tmp/claude-0/slots";; esac
    $S -m /home/user/models/$m.gguf -c 16384 --parallel 1 --port 8098 -t 4 $X > /tmp/claude-0/k14_srv.log 2>&1 &
    SP=$!; until curl -s localhost:8098/health | grep -q ok; do sleep 1; done
    echo "## $m $mode" >> k14_result.txt
    python3 k14_switch.py 8098 $mode >> k14_result.txt 2>&1
    kill $SP; wait $SP 2>/dev/null
  done
done
