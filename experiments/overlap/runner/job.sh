#!/bin/bash
# job.sh <name> <task_id> [extra args...]  終わった用事は飛ばす。途中で落ちた用事は消してやり直す
MURASAKI=${MURASAKI:-$HOME/murasaki}
name=$1; tid=$2; shift 2
o=~/w/runs/B/$name.$tid
if [ -s $o.jsonl ] && ! grep -q model_error $o.jsonl; then exit 0; fi
rm -f $o.jsonl $o.steps.jsonl $o.trace.jsonl $o.dump.jsonl
ensure_server() {
  curl -s localhost:8099/health | grep -q ok && return 0
  ( flock 9
    if ! curl -s localhost:8099/health | grep -q ok; then
      cd ~/w && ./llama.cpp/build/bin/llama-server -m models/Qwen3.5-4B-Q4_K_M.gguf -t 4 -c 65536 --parallel 2 --cache-ram 0 --ctx-checkpoints 2 --jinja --reasoning off --port 8099 --no-ui >> server.log 2>&1 9>&- &
      until curl -s localhost:8099/health | grep -q ok; do sleep 2; done
    fi ) 9>~/w/server.lock
}
ensure_server
cd ~/w/aw
~/w/venv/bin/python $MURASAKI/experiments/overlap/overlap_run.py --base-url http://127.0.0.1:8099/v1 --ids $tid \
  --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt \
  --out $o.jsonl --steps-out $o.steps.jsonl --trace-out $o.trace.jsonl \
  --dump $o.dump.jsonl --experiment B_${name}_$tid "$@" > $o.log 2>&1
echo "done $name $tid $(cut -c1-160 $o.jsonl)"
