"""有料のクラウドモデルで回す前の費用見積もり: ローカルの 4B の記録 (runs.jsonl の per_turn) から、入力・出力トークンに単価を掛ける。
  python3 bench/cost_estimate.py <note の一部> [--price sonnet-4.5 | --in 5 --out 25] [--turns] [--runs <jsonl>]
計算は bench/meter/cost.py (キャッシュ当たり込み: 読み出し 0.1 倍、書き込み 1.25 倍)。表には「キャッシュなし」の値も並べる。
往復ごとの入力は、その往復で送った文脈の全部。トークンはローカルの tokenizer の数で、Claude の数とは数 % ずれる。
注意: 4B の往復数や文脈の伸び方は、クラウドのモデルのものとは違う (4B は同じ呼び出しを繰り返しがち、強いモデルは早く終わる)。往復数の違いで見積もりはずれる。
前検査 (python3 -m bench.meter.precheck) の local_estimate 項目も同じ計算を使う。"""
import argparse, json, os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.dirname(HERE))
from bench.meter import cost as C

ap = argparse.ArgumentParser(); ap.add_argument("note")
ap.add_argument("--price", default="opus-4.5", choices=sorted(C.PRICES)); ap.add_argument("--in", dest="pin", type=float); ap.add_argument("--out", dest="pout", type=float)
ap.add_argument("--turns", action="store_true"); ap.add_argument("--runs", default=os.path.join(HERE, "results", "mcpmark", "runs.jsonl"))
a = ap.parse_args()
price = (a.pin if a.pin is not None else C.PRICES[a.price][0], a.pout if a.pout is not None else C.PRICES[a.price][1])
rows = [json.loads(l) for l in open(a.runs) if l.strip()]
rows = [r for r in rows if a.note in r.get("note", "") and r.get("per_turn")]
print("単価 入力 $%s / 出力 $%s (100 万トークンあたり)\n" % price)
print("| 課題 | 腕 | 合否 | 往復 | 入力トークン | 出力トークン | 最大の文脈(トークン) | キャッシュ当たり | 見積もり($ キャッシュ込み) | 見積もり($ キャッシュなし) |\n|---|---|---|---|---|---|---|---|---|---|")
tot = tot0 = 0.0; per = {}
for r in rows:
    tr = C.split_cache([(p[0], p[1]) for p in r["per_turn"]]); per[id(r)] = tr
    c = C.task_usd(tr, price); c0 = C.task_usd(tr, price, cache=False); tot += c; tot0 += c0
    hit = sum(t[2] for t in tr) / max(1, sum(t[0] for t in tr))
    print("| %s | %s | %s | %d | %d | %d | %d | %.0f%% | %.2f | %.2f |" % (r["task"], r["arm"], "合格" if r["ok"] else "不合格", r["turns"], r["prompt_tok"], r["gen_tok"], max(p[0] for p in r["per_turn"]), 100 * hit, c, c0))
print("| 計 | | | %d | %d | %d | | | %.2f | %.2f |" % (sum(r["turns"] for r in rows), sum(r["prompt_tok"] for r in rows), sum(r["gen_tok"] for r in rows), tot, tot0))
# 同じ呼び出しの繰り返し (per_turn の 4 つ目が 1 の往復、mcpmark_run が印を付ける): それを除いた見積もり。4B は繰り返しがちで、除くと強いモデルの形に近づく
if any(len(p) > 3 for r in rows for p in r["per_turn"]):
    print("\n同じ呼び出しの繰り返しを除いた見積もり (キャッシュ込み。繰り返しの往復の費用を引く。印の無い古い記録は除外)\n| 課題 | 繰り返しの往復 | 繰り返しを除いた($) |\n|---|---|---|")
    totx = 0.0
    for r in rows:
        if not any(len(p) > 3 for p in r["per_turn"]):
            continue
        tr = per[id(r)]; rep = [t for t, p in zip(tr, r["per_turn"]) if len(p) > 3 and p[3]]
        cx = C.task_usd(tr, price) - sum(C.turn_usd(pi, po, hit, wr, price) for pi, po, hit, wr in rep); totx += cx
        print("| %s | %d / %d | %.2f |" % (r["task"], len(rep), r["turns"], cx))
    print("| 計 | | %.2f |" % totx)
if a.turns:
    print("\n往復ごと (課題, 往復, 入力トークン, 出力トークン, 文脈の文字数, キャッシュ当たり, その往復の$, 累計$)")
    for r in rows:
        cum = 0
        for i, ((pi, po, hit, wr), p) in enumerate(zip(per[id(r)], r["per_turn"]), 1):
            u = C.turn_usd(pi, po, hit, wr, price); cum += u; print("%s,%d,%d,%d,%d,%d,%.4f,%.3f" % (r["task"], i, pi, po, p[2], hit, u, cum))
