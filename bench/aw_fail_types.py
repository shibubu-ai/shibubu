"""AppWorld の採点の記録 (experiments/outputs/<実験>/tasks/<id>/evaluation/report.md) から、落ちた確かめを型と数だけに数える。
文面は出さない。型は確かめの 1 行目の言い回しで決める:
  答え      "answers match"                         (最後に返した答えの値)
  余計な変更 "model changes match" / "no model changes" / "added or removed" (触ってはいけない記録を触った、足し引きした)
  変更の数   "exactly"                               (変えた記録の数)
  中身の値   それ以外の "match" / "equal" / "content" (変えた記録の中身)
  ほか       上のどれでもない
  python3 bench/aw_fail_types.py OUTPUTS_DIR/<実験> [id ...]
"""
import os, re, sys, json
from collections import Counter
def kind(first):
    f = first.lower()
    if "answers match" in f: return "答え"
    if "model changes match" in f or "no model changes" in f or "added or removed" in f: return "余計な変更"
    if "exactly" in f: return "変更の数"
    if any(w in f for w in ("match", "equal", "content", "same")): return "中身の値"
    return "ほか"
root = sys.argv[1]; ids = sys.argv[2:] or sorted(os.listdir(os.path.join(root, "tasks")))
total = Counter()
for i in ids:
    p = os.path.join(root, "tasks", i, "evaluation", "report.md")
    if not os.path.exists(p): continue
    txt = open(p).read()
    fails = txt.split("─ Fails ─")[-1] if "─ Fails ─" in txt else ""
    firsts = [m.group(1) for m in re.finditer(r">> Failed Requirement\n(.+)", fails)]
    c = Counter(kind(f) for f in firsts); total += c
    print(json.dumps({"id": i, "failed": len(firsts), **c}, ensure_ascii=False))
print(json.dumps({"id": "合計", **total}, ensure_ascii=False))
