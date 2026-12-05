"""W20 を 1 往復だけでふるう (SPEC P19): 基準の記録の「実行が例外で止まった往復」の次の 1 往復を、直す役ありとなしで比べる。

基準 (plain) を appworld_run.py --cache-dir で回すと、往復ごとの会話と返事が記録に残る。
最後の発言が "Execution failed" の会話が、失敗の次の往復。そこで
  なし: 基準のモデルが実際に書いた次のコード (記録の返事)
  あり: 直す役 (bench/variants/repair.py と同じ依頼: 失敗したコード、例外、API の説明だけ、履歴なし) が書いたコード
を、それまでのコードを新しい世界でやり直した状態で実行し、例外で止まらずに通るかを数える。
記録には用事の中身が入るので、--cache-dir はリポジトリの外に置く。結果 (数だけ) は --out に書く。
  BENCH_APPWORLD_DIR=~/w/appworld ~/w/appworld/venv/bin/python3 bench/w20_onestep.py --model M.gguf --cache-dir DIR --ids fac291d_1 d4e9306_1 --out bench/results/aw-screen/w20_onestep.json
"""
import argparse, glob, json, os, re, sys, urllib.request
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(HERE, "variants"))
sys.path.insert(0, os.path.join(HERE, "..", "experiments", "person-yardstick"))
import engine as E
import tasks
from appworld_run import extract_code
from appworld import AppWorld
import repair

FAIL = "Execution failed"


def run_codes(tid, codes, exp):
    """新しい世界で codes を順に実行し、最後の出力を返す。"""
    with AppWorld(task_id=tid, experiment_name=exp, random_seed=100, raise_on_extra_parameters=True) as w:
        out = ""
        for c in codes:
            out = w.execute(c)
        return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--cache-dir", required=True)
    ap.add_argument("--ids", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--port", type=int, default=8192)
    ap.add_argument("--max", type=int, default=40, help="ふるう往復の上限")
    ap.add_argument("--tags", nargs="+", default=["plain"], help="使う記録の試作名 (コードを書き換えない腕だけにする)")
    a = ap.parse_args()
    recs = [json.load(open(f)) for f in glob.glob(os.path.join(a.cache_dir, "*.json"))]
    recs = [r for r in recs if (r.get("tag") or "").split("|")[-1] in a.tags]
    instr = {}
    for tid in a.ids:
        with AppWorld(task_id=tid, experiment_name="w20_probe", random_seed=100) as w:
            instr[tid] = w.task.instruction
    cases = []
    for r in recs:
        m = r["messages"]
        if not (m and m[-1]["role"] == "user" and FAIL in m[-1]["content"][:40]):
            continue
        tid = next((t for t, s in instr.items() if any(s in (x.get("content") or "") for x in m)), None)
        if tid is None:
            continue
        cases.append((tid, len(m), r))
    cases.sort(key=lambda c: (c[0], c[1]))
    cases = cases[:a.max]
    B = tasks.BENCHES["appworld"]
    eng = E.Engine(a.model, port=a.port, ctx=B.CTX, extra=list(repair.Variant.engine_args) + list(getattr(B, "ENGINE_EXTRA", [])))
    rows = []
    try:
        fixer = repair.Variant(eng)
        for tid, n, r in cases:
            m = r["messages"]
            # 会話の中の、これまでに実行したコード (手本の会話は「Task:」の発言より前なので外す)
            start = max(i for i, x in enumerate(m) if x["role"] == "user" and "Task:" in (x.get("content") or "")) if any("Task:" in (x.get("content") or "") for x in m) else 0
            prev = [extract_code(x["content"])[0] for x in m[start:] if x["role"] == "assistant"]
            base_code = extract_code(r["out"]["choices"][0]["message"].get("content") or "")[0]
            fixer._depth, fixer._sent, fixer._pending = {}, set(), None
            req = fixer.rewrite_messages([dict(x) for x in m])
            body = {"messages": req, "temperature": 0, "seed": 100, "max_tokens": 1024}
            with urllib.request.urlopen(urllib.request.Request(eng.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                                               headers={"Content-Type": "application/json"}), timeout=3600) as resp:
                out = json.loads(resp.read())
            fix_code = extract_code(out["choices"][0]["message"].get("content") or "")[0]
            # 失敗したコードは実行済み (失敗した行の前までは効いている) なので、やり直しにも入れる
            base_out = run_codes(tid, prev + [base_code], "w20_base")
            fix_out = run_codes(tid, prev + [fix_code], "w20_fix")
            err = m[-1]["content"].strip().splitlines()[-2] if len(m[-1]["content"].strip().splitlines()) > 1 else ""
            rows.append(dict(task=tid, turn=n, error=re.sub(r"\s+", " ", err)[:80],
                             base_pass=not base_out.startswith(FAIL), fix_pass=not fix_out.startswith(FAIL),
                             fix_read=out.get("usage", {}).get("prompt_tokens"), fix_write=out.get("usage", {}).get("completion_tokens"),
                             fix_ms=round((out.get("timings") or {}).get("prompt_ms", 0) + (out.get("timings") or {}).get("predicted_ms", 0))))
            print(json.dumps(rows[-1]), flush=True)
    finally:
        eng.stop()
    s = dict(cases=len(rows), base_pass=sum(r["base_pass"] for r in rows), fix_pass=sum(r["fix_pass"] for r in rows),
             fix_ms_median=sorted(r["fix_ms"] for r in rows)[len(rows) // 2] if rows else None)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump({"summary": s, "rows": [{k: v for k, v in r.items() if k != "error"} | {"error_kind": r["error"].split(":")[0][:40]} for r in rows]},
              open(a.out, "w"), indent=1)
    print(json.dumps(s))


if __name__ == "__main__":
    main()
