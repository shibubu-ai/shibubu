"""回さずに数える (SPEC 応C30 と 応B22)。AppWorld の plain の記録 (experiments/outputs/*/tasks/*/logs/environment_io.md) から。

応C30: 道具の結果の中身のうち、後の往復のコードで一度も文字列として引かれない割合 (20% 未満なら「枝で回す」案を落とす)。
       結果を語 (英数字と @ . : / - _ の 3 文字以上の並び) に切り、後のコードに同じ並びが出るかを見る。語の長さで重みを付ける。
応B22: 長さ 3 の道具呼び出しの並び (apis.アプリ.API の名前だけ、引数は伏せる) が、別の用事でも出る割合 (10% 未満なら「再生」案を落とす)。
       「別の用事」は id が違うもの、より厳しく、筋書き (id の _ の前) が違うものの 2 通り。
数だけを出し、用事の中身は出さない。
  python3 bench/count_c30_b22.py [--root ~/w/appworld/experiments/outputs] [--json out.json]
"""
import argparse, glob, json, os, re

BLOCK = re.compile(r"### Environment Interaction \d+\n-+\n```python\n(.*?)\n```\n\n```\n(.*?)\n```", re.S)
WORD = re.compile(r"[A-Za-z0-9_@.:/\-]{3,}")
CALL = re.compile(r"apis\.(\w+)\.(\w+)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=os.path.expanduser("~/w/appworld/experiments/outputs"))
    ap.add_argument("--json")
    a = ap.parse_args()
    logs = {}
    for f in sorted(glob.glob(os.path.join(a.root, "*", "tasks", "*", "logs", "environment_io.md")), key=os.path.getmtime):
        exp = f.split(os.sep)[-5]
        if exp.startswith(("bench_plain", "arm_plain")):
            logs[f.split(os.sep)[-3]] = f  # 同じ用事は新しい記録を使う
    ref = tot = 0
    seqs = {}
    for tid, f in logs.items():
        steps = BLOCK.findall(open(f, encoding="utf-8", errors="replace").read())
        codes = [c for c, _ in steps]
        for i, (_, out) in enumerate(steps):
            later = "\n".join(codes[i + 1:])
            for w in WORD.findall(out):
                tot += len(w)
                ref += len(w) * (w in later)
        names = [a_ + "." + b for c in codes for a_, b in CALL.findall(c) if a_ != "api_docs"]
        seqs[tid] = [tuple(names[i:i + 3]) for i in range(len(names) - 2)]
    occ = shared_id = shared_sc = 0
    for tid, grams in seqs.items():
        others = set(g for t, gs in seqs.items() if t != tid for g in gs)
        others_sc = set(g for t, gs in seqs.items() if t.split("_")[0] != tid.split("_")[0] for g in gs)
        occ += len(grams)
        shared_id += sum(g in others for g in grams)
        shared_sc += sum(g in others_sc for g in grams)
    res = {"tasks": sorted(logs), "scenarios": len({t.split("_")[0] for t in logs}),
           "C30_unreferenced_share": round(1 - ref / tot, 3) if tot else None, "C30_result_chars": tot,
           "B22_trigrams": occ, "B22_shared_other_task": round(shared_id / occ, 3) if occ else None,
           "B22_shared_other_scenario": round(shared_sc / occ, 3) if occ else None}
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
