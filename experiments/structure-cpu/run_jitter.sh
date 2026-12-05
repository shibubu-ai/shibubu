#!/bin/sh
# 順 5 の回し方 (2026-12-01)。shared_t4 は遅い (4 スレッドが隣とぶつかる) ので回数を減らす。
# 1 回目の idle_pin が iso より遅かったので、2 回目は順を変えて取り直す。
M06=~/w/models/Qwen3-0.6B-Q8_0.gguf; M4=~/w/models/Qwen3.5-4B-Q4_K_M.gguf
python3 jitter.py --conds shared_t4 --reps 1 --out j06_shared_t4.json
python3 jitter.py --conds idle_t4,iso,idle_pin --reps 8 --out j06_round2.json
python3 jitter.py --model $M4 --conds idle_pin,iso,idle_t4,shared_t2 --n 64 --reps 3 --out j4b_a.json
python3 jitter.py --model $M4 --conds shared_t4 --n 32 --reps 1 --out j4b_shared_t4.json
echo ALL_DONE
