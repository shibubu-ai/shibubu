"""段 0 の数え (SPEC 0.7)。モデルを回さない。数だけを出し、用事の中身は出さない。
  W16: AppWorld dev のお手本の解 (solution.py) で、ページをめくり切る (page_index を回す) 用事の割合
  R11: 用事の文の文字合わせだけ (アプリの名前が文に出るか) で、使うアプリ (required_apps.json) を当てられる割合
  R16: 全 API の 1 行説明 (bench/variants/apilist.py と同じ文) のトークン数 (llama-server の /tokenize、なければ文字数 / 4)
  W2b: BFCL の評価用の回で、copy が落とした問いのうち、数の引数の正解が「書き方が違うだけの数」(w17b_count の b-num) を含む問いの数
  python3 bench/count_stage0.py --bfcl-run bench/results/runs/20261130-221745 [--tokenize-url http://127.0.0.1:8190]
"""
import argparse, glob, json, os, re, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE); sys.path.insert(0, os.path.join(HERE, "variants"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--appworld", default=os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld")))
    ap.add_argument("--bfcl-run")
    ap.add_argument("--tokenize-url")
    ap.add_argument("--json")
    a = ap.parse_args()
    D = os.path.join(a.appworld, "data")
    ids = open(os.path.join(D, "datasets", "dev.txt")).read().split()
    apps = sorted(f[:-5] for f in os.listdir(os.path.join(D, "api_docs", "standard")) if f.endswith(".json") and f[:-5] not in ("api_docs", "supervisor"))
    page = hit = hit_any = 0
    for t in ids:
        g = os.path.join(D, "tasks", t, "ground_truth")
        sol = open(os.path.join(g, "solution.py")).read()
        page += ("page_index" in sol) or ("find_all_from_pages(" in sol)  # お手本はページをめくり切る補助関数を使う
        need = set(json.load(open(os.path.join(g, "required_apps.json")))) - {"api_docs", "supervisor"}
        ins = json.load(open(os.path.join(D, "tasks", t, "specs.json")))["instruction"].lower()
        said = {x for x in apps if re.search(r"\b" + re.escape(x) + r"\b", ins)}
        hit += said == need
        hit_any += need <= said
    res = {"W16_dev_tasks": len(ids), "W16_paging_share": round(page / len(ids), 3),
           "R11_exact_apps_share": round(hit / len(ids), 3), "R11_all_needed_named_share": round(hit_any / len(ids), 3)}
    os.environ.setdefault("BENCH_APPWORLD_DIR", a.appworld)
    import apilist
    block = apilist.api_list()
    if a.tokenize_url:
        r = urllib.request.Request(a.tokenize_url + "/tokenize", data=json.dumps({"content": block}).encode(), headers={"Content-Type": "application/json"})
        res["R16_tokens"] = len(json.loads(urllib.request.urlopen(r, timeout=60).read())["tokens"])
    else:
        res["R16_tokens_est"] = len(block) // 4
    res["R16_chars"] = len(block)
    if a.bfcl_run:
        import bfcl, w17b_count as W
        Q = {q["id"]: q for s in bfcl.SUBSETS for q in bfcl.load(s)}
        n = bnum = 0
        for f in glob.glob(os.path.join(a.bfcl_run, "copy-*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                q = Q[r["id"]]
                if r["ok"] or q["subset"] == "irrelevance":
                    continue
                n += 1
                text = " ".join(m["content"] for m in q["question"][0] if m["role"] == "user")
                fns = {x["name"]: x for x in q["function"]}
                kinds = [W.classify(alts, fns.get(fn, {}).get("parameters", {}).get("properties", {}).get(k, {}), text)
                         for call in q["answer"] or [] for fn, args in call.items() for k, alts in args.items()]
                bnum += "b-num" in kinds
        res.update({"W2b_copy_failed": n, "W2b_failed_with_bnum_arg": bnum})
    print(json.dumps(res, indent=1))
    if a.json:
        json.dump(res, open(a.json, "w"), indent=1)


if __name__ == "__main__":
    main()
