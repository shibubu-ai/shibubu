#!/bin/bash
# 使い方: MURASAKI=~/murasaki bash run.sh jobs-runnerNN.txt
# 前提: ~/w/llama.cpp (779b413 を -DGGML_NATIVE=ON で llama-server だけビルド)、~/w/models/Qwen3.5-4B-Q4_K_M.gguf (unsloth)、
#       ~/w/venv (python3.11 で pip install appworld icecream)、~/w/aw (appworld install、appworld download data、公式の写し appworld-repo)
set -e
MURASAKI=${MURASAKI:-$HOME/murasaki}; export MURASAKI
mkdir -p ~/w/runs/B ~/w/skills
cd ~/w/aw
B=$MURASAKI/experiments/overlap/build_skills.py
T="e85d92a_1 e85d92a_2 e85d92a_3 cf6abd2_1 cf6abd2_2 cf6abd2_3 60d0b5b_1 60d0b5b_2 60d0b5b_3 7d7fbf6_1 7d7fbf6_2 7d7fbf6_3"
D="50e1ac9_1 fac291d_1 530b157_1 4ec8de5_1 b119b1f_1 d4e9306_1"
[ -s ~/w/skills/u3.jsonl ] || ~/w/venv/bin/python $B --kind u3 --targets $T --out ~/w/skills/u3.jsonl
[ -s ~/w/skills/z2.jsonl ] || ~/w/venv/bin/python $B --kind z2 --split train --exclude-scenarios e85d92a cf6abd2 60d0b5b 7d7fbf6 --out ~/w/skills/z2.jsonl
[ -s ~/w/skills/x8.jsonl ] || ~/w/venv/bin/python $B --kind x8 --ids $D --out ~/w/skills/x8.jsonl
[ -s ~/w/skills/gt.jsonl ] || ~/w/venv/bin/python $B --kind gt --ids $D --out ~/w/skills/gt.jsonl
[ -s ~/w/skills/ep.jsonl ] || ~/w/venv/bin/python $B --kind ep --split train --out ~/w/skills/ep.jsonl
[ -s ~/w/skills/m4.jsonl ] || cp /mnt/project-files/agentos/implementer5/m4.jsonl ~/w/skills/ 2>/dev/null || true
sed "s|SKILLS|$HOME/w/skills|g" "$1" | xargs -P 2 -L 1 bash $MURASAKI/experiments/overlap/runner/job.sh
for f in ~/w/runs/B/*.jsonl; do case $f in *steps*|*trace*|*dump*) continue;; esac; [ -s $f ] && echo "$(basename $f .jsonl) $(jq -c '[.finished,.called_complete,.steps,.written_tokens,.procs_called,.tests_passed,.stop]' $f)"; done
