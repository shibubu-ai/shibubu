"""書いたトークンと読んだトークンの中身を分ける (SPEC 12.1 の数え方を BFCL に当てたもの)。

plain の回の 1 問ごとの記録 (モデルが書いた JSON の tool_calls) を読み、トークン数を次に分ける:
  書いた: 決まった文字 (言語が書ける: <tool_call>、括弧、キー名、道具が 1 つなら道具名)
          / 文脈から写せる値 (依頼文にそのまま出てくる文字列や数) / 選択と生成 (道具名の選択、写せない値) / 呼び出しの外の説明
  読んだ: どの問題でも変わらない文 (テンプレートと指示) / 道具の説明 / 依頼文
トークン数は部分ごとに区切って数えた和なので、通しで数えた値と少しずれる (近似)。
  python3 bench/anatomy.py --model ~/w/models/Qwen3-0.6B-Q8_0.gguf [回の id]
結果は bench/results/anatomy.jsonl に積み、report.py が表にする。
"""
import argparse, glob, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import engine as E
import bfcl


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("run", nargs="?")
    a = ap.parse_args()
    runs = sorted(glob.glob(os.path.join(HERE, "results", "runs", "*")))
    run = os.path.join(HERE, "results", "runs", a.run) if a.run else next(r for r in reversed(runs) if glob.glob(r + "/plain-*.jsonl"))
    e = E.Engine(a.model, port=8191, ctx=8192)
    n = lambda s: len(e.tokenize(s)) if s else 0
    qs = {q["id"]: q for s in bfcl.SUBSETS for q in bfcl.load(s)}
    tot = dict(w_fixed=0, w_copy=0, w_choice=0, w_prose=0, r_fixed=0, r_tools=0, r_question=0, n=0)
    try:
        for f in sorted(glob.glob(run + "/plain-*.jsonl")):
            for l in open(f):
                r = json.loads(l)
                q = qs[r["id"]]
                user = "\n".join(m["content"] for m in q["question"][0])
                tools = bfcl.to_openai_tools(q["function"])
                full = e.apply_template(q["question"][0], tools)
                rq, rt = n(user), n("\n".join(json.dumps(t, ensure_ascii=False) for t in tools))
                tot["r_question"] += rq; tot["r_tools"] += rt; tot["r_fixed"] += max(0, n(full) - rq - rt)
                msg = json.loads(r["raw"]) if r.get("raw", "").startswith("{") else {}
                tot["w_prose"] += n(msg.get("content") or "")
                for c in r.get("calls") or []:
                    (name, args), = c.items()
                    whole = '<tool_call>\n{"name": "%s", "arguments": %s}\n</tool_call>' % (name, json.dumps(args, ensure_ascii=False))
                    vals = [json.dumps(v, ensure_ascii=False) for v in (args.values() if isinstance(args, dict) else [])]
                    vt = sum(n(v) for v in vals)
                    copy = sum(n(v) for v, raw in zip(vals, args.values()) if str(raw) and str(raw).lower() in user.lower())
                    name_t = n(name)
                    fixed = n(whole) - vt - (0 if len(q["function"]) == 1 else name_t)
                    tot["w_fixed"] += max(0, fixed); tot["w_copy"] += copy
                    tot["w_choice"] += (vt - copy) + (0 if len(q["function"]) == 1 else name_t)
                tot["n"] += 1
    finally:
        e.stop()
    row = dict(run_id=os.path.basename(run), bench="bfcl", **tot)
    with open(os.path.join(HERE, "results", "anatomy.jsonl"), "a") as fo:
        fo.write(json.dumps(row) + "\n")
    w = sum(tot[k] for k in tot if k.startswith("w_")) or 1
    rd = sum(tot[k] for k in tot if k.startswith("r_")) or 1
    print("written: fixed %.0f%% copy %.0f%% choice %.0f%% prose %.0f%%" % tuple(100 * tot[k] / w for k in ("w_fixed", "w_copy", "w_choice", "w_prose")))
    print("read: fixed %.0f%% tools %.0f%% question %.0f%%" % tuple(100 * tot[k] / rd for k in ("r_fixed", "r_tools", "r_question")))


if __name__ == "__main__":
    main()
