"""W17b の前に数える (モデルを回さない): BFCL の調整用 (dev) の正解で、文字列と数の引数の値がどこから来るか。

  (a) 依頼文からそのまま写せる (依頼文に同じ文字の並びがある。数は依頼文の数字と同じ値)
  (b) 型だけで決まる変換で作れる (道具の名前や説明は見ない)
      b-case   大文字小文字だけ違う (文字列の型)
      b-num    数の型: 依頼文の数を、数字の書き方を変えて取り出す ("1,000"、"5km"、"$20"、"five"、"20%" → 20)
      b-enum   選択肢の型: 依頼文の語にいちばん近い選択肢 (difflib) が正解
      b-date   日付: 依頼文の日付の書き方を ISO などに直すと正解 (型の宣言に date があるかも別に数える)
  (c) どちらでもない
正解に別解があるときは、どれか 1 つが (a) なら (a)、次に (b)。省いてよい引数 ("") は数えない。
  python3 bench/w17b_count.py [--split dev] [--json out.json]
"""
import argparse, difflib, json, re, sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import tasks

WORDS = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen "
                                    "sixteen seventeen eighteen nineteen twenty".split())}
WORDS.update({"thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90, "hundred": 100,
              "thousand": 1000, "million": 10 ** 6, "billion": 10 ** 9, "half": 0.5, "dozen": 12})
MONTHS = {m: i + 1 for i, m in enumerate("january february march april may june july august september october november december".split())}
MONTHS.update({m[:3]: v for m, v in list(MONTHS.items())})


def nums_plain(text):
    return {float(x) for x in re.findall(r"(?<![\w.])-?\d+(?:\.\d+)?(?![\w])", text)}


def nums_loose(text):
    out = {float(x.replace(",", "")) for x in re.findall(r"-?\d[\d,]*(?:\.\d+)?", text) if x.replace(",", "").replace("-", "").replace(".", "", 1).isdigit()}
    for w in re.findall(r"[a-z]+", text.lower()):
        if w in WORDS:
            out.add(float(WORDS[w]))
    out |= {v / 100 for v in list(out)}  # "20%" → 0.2
    return out


def dates(text):
    """依頼文の日付を (年, 月, 日) で。"""
    out = set()
    t = text.lower()
    for y, m, d in re.findall(r"(\d{4})[-/.](\d{1,2})[-/.](\d{1,2})", t):
        out.add((int(y), int(m), int(d)))
    for a, b, y in re.findall(r"(\d{1,2})[-/.](\d{1,2})[-/.](\d{4})", t):
        out |= {(int(y), int(a), int(b)), (int(y), int(b), int(a))}
    for mo, d, y in re.findall(r"([a-z]{3,9})\.? (\d{1,2})(?:st|nd|rd|th)?,? (\d{4})", t):
        if mo in MONTHS:
            out.add((int(y), MONTHS[mo], int(d)))
    for d, mo, y in re.findall(r"(\d{1,2})(?:st|nd|rd|th)? (?:of )?([a-z]{3,9}),? (\d{4})", t):
        if mo in MONTHS:
            out.add((int(y), MONTHS[mo], int(d)))
    return out


def as_date(s):
    m = re.fullmatch(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", s) or None
    if m:
        return (int(m.group(1)), int(m.group(2)), int(m.group(3)))
    m = re.fullmatch(r"(\d{1,2})[-/](\d{1,2})[-/](\d{4})", s)
    if m:
        return (int(m.group(3)), int(m.group(1)), int(m.group(2)))
    return None


def classify(alts, pk, text):
    t = pk.get("type", "string")
    if t in ("integer", "float", "number"):
        vals = [float(a) for a in alts if isinstance(a, (int, float)) and not isinstance(a, bool)]
        if not vals:
            return None
        if any(v in nums_plain(text) for v in vals):
            return "a"
        if any(v in nums_loose(text) for v in vals):
            return "b-num"
        return "c"
    if t != "string":
        return None
    ss = [a for a in alts if isinstance(a, str) and a != ""]
    if not ss:
        return None
    if any(s in text for s in ss):
        return "a"
    if any(s.lower() in text.lower() for s in ss):
        return "b-case"
    if isinstance(pk.get("enum"), list) and pk["enum"]:
        words = re.findall(r"[\w'-]+", text)
        grams = {" ".join(words[i:j]) for i in range(len(words)) for j in range(i + 1, min(len(words), i + 4) + 1)}
        best = max(pk["enum"], key=lambda e: max((difflib.SequenceMatcher(None, str(e).lower(), g.lower()).ratio() for g in grams), default=0))
        if best in ss:
            return "b-enum"
    ds = dates(text)
    if any(as_date(s) in ds for s in ss if as_date(s)):
        return "b-date"
    return "c"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="dev")
    ap.add_argument("--json")
    a = ap.parse_args()
    B = tasks.BENCHES["bfcl"]
    count = {"string": {}, "number": {}}
    examples, date_declared = {}, 0
    nq = 0
    for sub in B.SUBSETS:
        if sub == "irrelevance":
            continue
        for q in B.load(sub, None, a.split):
            nq += 1
            text = " ".join(m["content"] for m in q["question"][0] if m["role"] == "user")
            fns = {f["name"]: f for f in q["function"]}
            for call in q["answer"] or []:
                for fn, args in call.items():
                    props = fns.get(fn, {}).get("parameters", {}).get("properties", {})
                    for k, alts in args.items():
                        pk = props.get(k, {})
                        c = classify(alts, pk, text)
                        if c is None:
                            continue
                        kind = "number" if pk.get("type") in ("integer", "float", "number") else "string"
                        count[kind][c] = count[kind].get(c, 0) + 1
                        if c == "b-date" and (pk.get("format") == "date" or "date" in str(pk.get("type"))):
                            date_declared += 1
                        if c != "a":
                            examples.setdefault(c, []).append({"id": q["id"], "param": k, "want": alts[:2]})
    res = {"split": a.split, "questions": nq, "count": count, "b_date_with_declared_type": date_declared,
           "examples": {k: v[:12] for k, v in examples.items()}}
    for kind, c in count.items():
        n = sum(c.values()) or 1
        print("%s args: %d  " % (kind, n) + "  ".join("%s %d (%.1f%%)" % (k, v, 100 * v / n) for k, v in sorted(c.items())))
    print("b-date whose schema declares a date type:", date_declared)
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1, ensure_ascii=False)


if __name__ == "__main__":
    main()
