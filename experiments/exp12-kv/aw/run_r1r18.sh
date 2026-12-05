#!/bin/bash
# R3b (0.6B と 0.8B) のあと、AppWorld dev (用事ごとに 1 つ目の変形、先頭 6 件) を 3 つの腕で。
# 腕ごとにサーバを 1 つずつ立てておき (idle のサーバは CPU を使わない)、用事ごとに 3 つの腕を順に回す。
# 推論はコア 0,1 (-t 2)、AppWorld と道具はコア 2,3 (SPEC 0.6 の決まり 7)。--resume で続きから。
S=/home/user/llama.cpp/build/bin/llama-server
K=/home/user/murasaki/experiments/exp12-kv
L=/tmp/claude-0/r1r18; mkdir -p $L
if [ ! -s $K/r3b_result.txt ]; then
  for m in Qwen3-0.6B-Q8_0 Qwen3.5-0.8B-Q8_0; do
    taskset -c 0,1 $S -m /home/user/models/$m.gguf -c 16384 --parallel 1 --port 8098 -t 2 --cache-ram 1024 > $L/r3_srv_$m.log 2>&1 &
    SP=$!; until curl -s localhost:8098/health | grep -q ok; do sleep 1; done
    echo "## $m" >> $K/r3b_result.tmp
    taskset -c 2,3 python3 $K/r3_stream.py 8098 20 >> $K/r3b_result.tmp 2>&1
    kill $SP; wait $SP 2>/dev/null
  done
  mv $K/r3b_result.tmp $K/r3b_result.txt
fi
cd /home/user/aw; . venv/bin/activate
cp $K/aw_arms.py /home/user/murasaki/experiments/person-yardstick/appworld_run.py .
# 腕ごとにサーバを 1 つ、コアを 1 つずつ (chat=0、reorder=1、branch=2、AppWorld と道具=3) で同時に回す。
# 時間は比べず、終わった件数・テスト・読んだトークンだけを比べる (spec 2 の決め、2026-12-01 04:22Z)。
# 3 つ並べて OOM になったので、重みの詰め直しを切って (--no-repack、重みを mmap で 3 つのサーバが共有)、--cache-ram 512 と --ctx-checkpoints 8 に絞る。サーバは腕の 6 件のあいだ立てたまま (前の用事の状態が RAM に残る)。
IDS=$(python3 -c "from appworld.task import load_task_ids; print(' '.join(load_task_ids('dev')[::3][:6]))")
echo "ids: $IDS" > $L/ids.txt
run_arm() {
  arm=$1; core=$2; port=$3
  case $arm in chat) A="--arm chat";; reorder) A="--arm append --reorder";; branch) A="--arm append --reorder --branch";; esac
  taskset -c $core $S -m /home/user/models/Qwen3.5-4B-Q4_K_M.gguf -c 32768 --parallel 1 --jinja --reasoning off --port $port -t 1 \
    --cache-ram 512 --ctx-checkpoints 8 --no-repack > $L/srv_$arm.log 2>&1 &
  SP=$!; until curl -s localhost:$port/health | grep -q ok; do sleep 2; done
  for tid in $IDS; do
    grep -q "\"$tid\"" $K/aw/${RUN:-r1r18}_$arm.jsonl 2>/dev/null && continue
    R18_LOG=$K/aw/r18_folds_${RUN:-r1r18}.jsonl taskset -c 3 python3 aw_arms.py $A --base-url http://127.0.0.1:$port/v1 \
      --prompt-file appworld-repo/experiments/prompts/react_code_agent/instructions.txt \
      --ids $tid --experiment ${RUN:-r1r18}_$arm --out $K/aw/${RUN:-r1r18}_$arm.jsonl --steps-out $K/aw/${RUN:-r1r18}_$arm.steps.jsonl --resume >> $L/aw_$arm.log 2>&1
    echo "$(date -u +%H:%M) $tid $arm done" >> $L/progress.txt
  done
  kill $SP; wait $SP 2>/dev/null
}
run_arm chat 0 8101 & run_arm reorder 1 8102 & run_arm branch 2 8103 &
wait
echo ALL_DONE >> $L/progress.txt
