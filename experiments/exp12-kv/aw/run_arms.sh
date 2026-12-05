#!/bin/bash
# AppWorld dev、用事ごとに 1 つ目の変形、先頭 4 件を、3 通りで回す。腕ごとにサーバを立て直す。
cd /home/user/aw; . venv/bin/activate
for arm in "chat" "append" "append --reorder"; do
  name=r12_$(echo $arm | tr -d ' -')
  /home/user/llama.cpp/build/bin/llama-server -m /home/user/models/Qwen3.5-4B-Q4_K_M.gguf -c 32768 --parallel 1 --jinja --reasoning off --port 8099 -t 4 > /tmp/claude-0/aw_srv_$name.log 2>&1 &
  SP=$!
  until curl -s localhost:8099/health | grep -q ok; do sleep 2; done
  python3 aw_arms.py --arm $arm --base-url http://127.0.0.1:8099/v1 --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt \
     --ids fac291d_1 d4e9306_1 --experiment $name --out $name.jsonl --steps-out $name.steps.jsonl --resume > /tmp/claude-0/aw_$name.log 2>&1
  kill $SP; wait $SP 2>/dev/null
done
