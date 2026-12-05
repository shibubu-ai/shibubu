"""SPEC H23 段 0: 依頼文から機械的に「答える用事か (答えは値)、やる用事か (答えは空)」を決める。決まりは train の依頼文だけで作った。
dev で、正解の答えが空かどうかを当てる割合を数える (test の答えは見ない)。出力は数だけ。
  python3 answer_kind.py APPWORLD_DATA_DIR
"""
import json, re, sys, os
Q_WORDS = ("what", "how", "which", "who", "whom", "whose", "when", "where", "why", "name", "tell", "is", "are", "do", "does", "did", "can", "count", "find out")
def kind(instruction):
    """'answer' か 'action' を返す。最初の文が疑問詞で始まるか、? を含む文があれば答える用事。"""
    s = instruction.strip()
    first = re.split(r"(?<=[.?!])\s+", s)[0].lower()
    if "?" in s: return "answer"
    if first.startswith(Q_WORDS): return "answer"
    return "action"
def kind_v2(instruction):
    """v1 の前方一致を、単語の境目で見る形に直したもの (dev で見つけた誤りの直し。dev の数字はこの版の証拠にならない)。"""
    s = instruction.strip()
    first = re.split(r"(?<=[.?!])\s+", s)[0].lower()
    if "?" in s: return "answer"
    if re.match(r"^(%s)\b" % "|".join(re.escape(w) for w in Q_WORDS), first): return "answer"
    return "action"
def score(data, split):
    ids = [l.strip() for l in open(os.path.join(data, "datasets", split + ".txt")) if l.strip()]
    tp = tn = fp = fn = 0  # 陽性 = 答える用事
    for i in ids:
        ins = json.load(open(os.path.join(data, "tasks", i, "specs.json")))["instruction"]
        gold = "action" if json.load(open(os.path.join(data, "tasks", i, "ground_truth", "answer.json"))) is None else "answer"
        k = kind(ins)
        tp += k == gold == "answer"; tn += k == gold == "action"; fp += k == "answer" and gold == "action"; fn += k == "action" and gold == "answer"
    n = len(ids)
    return {"split": split, "n": n, "correct": tp + tn, "acc": round((tp + tn) / n * 100, 1),
            "answer_read_as_action": fn, "answer_read_as_action_pct": round(fn / n * 100, 1), "action_read_as_answer": fp}
if __name__ == "__main__":
    d = sys.argv[1]
    for sp in ("train", "dev"):
        print(json.dumps(score(d, sp)))
