"""H20b の決める数字: 同じ呼び出し (同じ道具・同じ引数) を 3 回目以降も出した回数を、腕ごと・用事ごとに数える。モデルは回さない。
  python3 bench/h20b_count.py <AppWorld の experiments/outputs> arm_pager arm_pager_h20b
pager の腕は記録 (api_calls.jsonl) で、同じ (method, url, data) の 3 回目以降の数。
pager_h20b の腕は、切った回数 (出力の「already made N times」) + 記録に残った 3 回目以降の数 (切る前に通った分。ふつう 0)。
注: 記録には pager がめくるための呼び出しも入る。めくりの各ページも同じ鍵で数えるので、pager の腕の数は多めに出る。"""
import collections, glob, json, os, re, sys

root = sys.argv[1]
for arm in sys.argv[2:]:
    tot = 0
    for d in sorted(glob.glob(os.path.join(root, arm, "tasks", "*"))):
        c = collections.Counter()
        for l in open(os.path.join(d, "logs", "api_calls.jsonl")):
            r = json.loads(l)
            c[(r["method"], r["url"], json.dumps(r.get("data"), sort_keys=True))] += 1
        logged = sum(max(0, n - 2) for n in c.values())
        io = open(os.path.join(d, "logs", "environment_io.md")).read()
        cut = len(re.findall(r"was already made \d+ times", io))
        print(arm, os.path.basename(d), "3rd+_logged=%d cut=%d total=%d" % (logged, cut, logged + cut))
        tot += logged + cut
    print(arm, "TOTAL", tot)
