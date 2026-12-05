"""memory_vector の枚 (S01) を区切りに割る。割り当て表の id は memory_vector_ の前置きと前置き会話が抜けているので、
公式の道具が 0 件と判断する。ここでは場面ごとに前置き会話を先に入れ、試験の問いを 8 件ずつ区切る。
  ~/w/bfclv4/venv/bin/python -I bench/bfcl4_memory_chunks.py <出力先> [区分 memory_vector]
"""
import json, os, sys
from bfcl_eval.utils import load_dataset_entry
out = sys.argv[1]; cat = sys.argv[2] if len(sys.argv) > 2 else "memory_vector"
os.makedirs(out, exist_ok=True)
e = load_dataset_entry(cat); k = 0
for sc in ["customer", "student", "healthcare", "finance", "notetaker"]:
    pre = [x["id"] for x in e if "prereq" in x["id"] and x["scenario"] == sc]
    ts = [x["id"] for x in e if "prereq" not in x["id"] and x["scenario"] == sc]
    for i in range(0, len(ts), 8):
        json.dump({cat: pre + ts[i:i + 8]}, open(f"{out}/S01_{k:02d}.json", "w")); k += 1
print(k, "区切り")
