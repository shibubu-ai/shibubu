"""学習に使うデータに、評価用 (test) の問題が混ざっていないかを弾く。

学習が要る段 (SPEC 12 章の W6b、W7、R5 など) は、学習データを作ったら必ずこれを通す。
  python3 bench/guard.py 学習データ.jsonl [--bench bfcl]
弾く条件 (どれか 1 つで失敗、終了コード 1):
  - 評価用の問題の id がデータに出てくる
  - 評価用の問題文 (正規化したもの) から取った 13 語の並びがデータに出てくる (GPT-3 などの汚染検査と同じ 13-gram)
dev の問題は学習に使ってよい (調整用なので)。ただし dev で学習したら、dev の数字は表の結論に使わない。
"""
import argparse, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import tasks

N = 13


def words(s):
    return re.sub(r"[^\w\s]", " ", str(s).lower()).split()


def grams(s):
    w = words(s)
    return {" ".join(w[i:i + N]) for i in range(max(0, len(w) - N + 1))} if len(w) >= N else ({" ".join(w)} if len(w) >= 6 else set())


def test_items(bench):
    B = tasks.BENCHES[bench]
    items = []
    for sub in B.SUBSETS:
        for q in tasks.pick(B.load(sub, None, "all"), "all", None):
            if tasks.split_of(q["id"]) != "test":
                continue
            text = q["question"][0][-1]["content"] if "question" in q and isinstance(q["question"], list) else q.get("input", "")
            items.append((q["id"], text))
    return items


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("data")
    ap.add_argument("--bench", default="bfcl", choices=["bfcl", "longqa"])
    a = ap.parse_args()
    data = open(a.data, encoding="utf-8", errors="replace").read()
    norm = " ".join(words(data))
    ids = set(re.findall(r"[\w]+_\d+", data))
    bad = []
    for qid, text in test_items(a.bench):
        if qid in ids:
            bad.append((qid, "id"))
            continue
        if any(g in norm for g in grams(text)):
            bad.append((qid, "13-gram"))
    if bad:
        print("NG: 評価用の問題が %d 件混ざっている。例: %s" % (len(bad), bad[:10]))
        sys.exit(1)
    print("OK: 評価用の問題は混ざっていない")


if __name__ == "__main__":
    main()
