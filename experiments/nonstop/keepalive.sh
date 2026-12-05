#!/bin/bash
# モデルの台と run_dev.sh を 1 つの追跡されるコマンドで回す。台が落ちたら見張りが立て直す。
# 仕事の側は、台に届かない間は待ちになり (nonstop.py の model_down)、戻ったら続ける。
cd ~/w
up() { curl -sf localhost:8099/health >/dev/null; }
start_server() {
  echo "$(date -u +%FT%TZ) start llama-server" >> ~/w/keepalive.log
  # --cache-ram 0: 席の外に前置きを RAM でためない (既定 8GB で、メモリの上限に当たって落ちた)
  ~/w/llama.cpp/build/bin/llama-server -m ~/w/models/Qwen3.5-4B-Q4_K_M.gguf -t 4 -c $(( ${CTX:-32768} * 3 )) --parallel 3 --cache-ram 0 \
     --jinja --reasoning off --port 8099 --no-webui >> ~/w/server.log 2>&1 &
  for i in $(seq 120); do up && return; sleep 1; done
}
up || start_server
( while true; do sleep 10; up || { sleep 5; up || start_server; }; done ) &
WATCH=$!
cd ~/w/appworld && . venv/bin/activate
if [ "${CTX:-32768}" = 32768 ]; then /home/user/murasaki/experiments/nonstop/run_dev.sh && /home/user/murasaki/experiments/nonstop/run_dev2.sh && /home/user/murasaki/experiments/nonstop/run_dev3.sh; else /home/user/murasaki/experiments/nonstop/run_dev3.sh; fi
kill $WATCH
