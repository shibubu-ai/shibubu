"""inv30 の続き: 「取りすぎ」の件で、お手本の書き込みの対象の行と、モデルが余計に書いた行を、読んだ一覧の中の 1 つの欄で分けられるか数える。
手元の記録の、重複を除いた用事ごと（同じ用事は 1 件）。数字と id だけを出す。
  cd ~/aw && python /home/user/murasaki/experiments/inv30/q0b.py --out /home/user/murasaki/experiments/inv30/results/q0b.json
分けられる欄の型: 真偽・少数の値（一覧の中で 5 種類以下）、または順序のある数（お手本の行がすべて余計な行より小さい、または大きい）。
依頼文の語と欄の名前が重なるか（例: 依頼文の "current" と欄 is_current）も数える。
"""
import argparse, glob, json, os, re, sys
from collections import Counter
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "inv20")); sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
from q0 import run_oracle, leaves
import aw_fail_class as C
from appworld.task import Task


def ids_of(call):
    s = [int(x) for x in re.findall(r"/(\d+)", call["url"])]
    for v in (call.get("data") or {}).values():
        if isinstance(v, (int, str)) and str(v) not in ("",):
            s.append(v)
    return {str(x) for x in s}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.path.expanduser("~/aw/data"))
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    seen, rows, res = set(), [], Counter()
    for out in sorted(glob.glob("runs/inv10b_s*.jsonl")) + sorted(glob.glob("runs/inv10_*.jsonl")):
        if out.endswith(".claims.jsonl"):
            continue
        base = os.path.basename(out)[:-6]
        expname = "inv10b_s" + base[-1] if base.startswith("inv10b_s") else ("inv10" if base == "inv10_train" else "inv10w" + base[-1])
        for l in open(out):
            rec = json.loads(l)
            tid = rec["id"]
            if rec.get("finished") or tid in seen:
                continue
            td = os.path.join("experiments", "outputs", expname, "tasks", tid)
            if not os.path.exists(td):
                continue
            info = C.classify(rec, td, a.data)
            if info["class"] != "どれでもない":
                continue
            logp = os.path.join(td, "logs", "api_calls.jsonl")
            mcalls = [json.loads(x) for x in open(logp) if x.strip()]
            mw = [c for c in mcalls if C.is_write(c)]
            calls, done, answer = run_oracle(tid)
            ow = [(app, api, args, r) for app, api, args, r in calls if False]
            gt = json.load(open(os.path.join(a.data, "tasks", tid, "ground_truth", "api_calls.json")))
            gw = [c for c in gt if C.is_write(c)]
            from collections import Counter as K
            mu = K((c["method"].lower(), c["url"]) for c in mw); gu = K((c["method"].lower(), c["url"]) for c in gw)
            if not (sum((mu - gu).values()) > 0 and sum((gu - mu).values()) == 0):
                continue
            seen.add(tid)
            gset = {(c["method"].lower(), c["url"]) for c in gw}
            extra = [c for c in mw if (c["method"].lower(), c["url"]) not in gset]
            O = set().union(*[ids_of(c) for c in gw]); E = set().union(*[ids_of(c) for c in extra]) - O
            instr = Task.load(tid).instruction.lower()
            iw = set(re.findall(r"[a-z]+", instr))
            best = None
            for app, api, args, r in calls:
                if not isinstance(r, list) or not r or not all(isinstance(x, dict) for x in r):
                    continue
                orow = [x for x in r if any(str(v) in O for _, v in leaves(x))]
                erow = [x for x in r if any(str(v) in E for _, v in leaves(x)) and x not in orow]
                if not orow or not erow:
                    continue
                for k in r[0]:
                    ov = [x.get(k) for x in orow]; ev = [x.get(k) for x in erow]
                    if any(isinstance(v, (dict, list)) or v is None for v in ov + ev):
                        continue
                    allv = {json.dumps(x.get(k)) for x in r}
                    sep_eq = not ({json.dumps(v) for v in ov} & {json.dumps(v) for v in ev})
                    sep_ord = all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in ov + ev) and (max(ov) < min(ev) or min(ov) > max(ev))
                    # 行ごとに値が違う欄（題名など）は、どんな分け方でも「分けられる」ので数えない。値の重なる欄か、順序のある欄だけ
                    repeated = len({json.dumps(v) for v in ov}) < len(ov) or len({json.dumps(v) for v in ev}) < len(ev) or len(allv) < len(r)
                    if (sep_eq and repeated) or sep_ord:
                        lowcard = len(allv) <= 5
                        name_hit = bool(set(re.findall(r"[a-z]+", k.lower())) & iw)
                        cand = dict(field_is_id_like=bool(re.search(r"(^|_)id$", k)), lowcard=lowcard, ordered=bool(sep_ord), name_in_instruction=name_hit, rows=len(r), oracle_rows=len(orow), extra_rows=len(erow))
                        if not cand["field_is_id_like"] and (best is None or (cand["name_in_instruction"], cand["ordered"], cand["lowcard"]) > (best["name_in_instruction"], best["ordered"], best["lowcard"])):
                            best = dict(cand, field=k)
            rec_row = {"id": tid, "separable": bool(best), **({k: v for k, v in best.items() if k != "field"} if best else {})}
            rows.append(rec_row)
            res["tasks"] += 1; res["separable"] += bool(best)
            res["separable_name_in_instruction"] += bool(best and best["name_in_instruction"])
            res["separable_lowcard_or_ordered"] += bool(best and (best["lowcard"] or best["ordered"]))
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    json.dump({"summary": dict(res), "rows": rows}, open(a.out, "w"), ensure_ascii=False, indent=1)
    print(json.dumps(dict(res), ensure_ascii=False))
    for r in rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
