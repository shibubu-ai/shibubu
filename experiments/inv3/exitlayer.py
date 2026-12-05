"""I3: 書いた呼び出しのトークンごとに、何層目で答え (最終層の 1 位) が決まるかを数える (logit lens)。
トークンを 3 種に分ける:
  fixed  : 言語が書ける決まった文字 (括弧、引用符、キー名、道具名。道具の定義の中にある文字列)
  copy   : 依頼文にある文字列を写したもの (W2 の値)
  choice : それ以外 (モデルが選んだり作ったりした値)
「決まる層」= その層以降ずっと最終層の 1 位と同じになる最初の層。

python3 experiments/inv3/exitlayer.py experiments/inv1/out/gen.jsonl experiments/inv3/out/exit.json [dev]
"""
import json, os, sys, collections
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import bfcl

MODEL = os.path.expanduser("~/w/models/Qwen3-0.6B")
torch.set_num_threads(int(os.environ.get("INV_THREADS", "2")))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
norm, head = model.model.norm, model.lm_head
qmap = {q["id"]: q for s in bfcl.SUBSETS for q in bfcl.load(s)}
split = sys.argv[3] if len(sys.argv) > 3 else "dev"
rows = [json.loads(l) for l in open(sys.argv[1])]
rows = [r for r in rows if r["rep"] == 0 and r["split"] == split and r["calls"]]
limit = int(os.environ.get("INV_LIMIT", "200"))
rows = rows[::max(1, len(rows) // limit)][:limit]

stats = collections.defaultdict(list)   # kind -> exit layer list
okstats = collections.defaultdict(list)
for i, r in enumerate(rows):
    q = qmap[r["id"]]
    msgs, tools = q["question"][0], bfcl.to_openai_tools(q["function"])
    prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    m = {"role": "assistant", "content": r["msg"].get("content") or "",
         "tool_calls": [{"type": "function", "function": t["function"]} for t in r["msg"]["tool_calls"]]}
    full = tok.apply_chat_template(msgs + [m], tools=tools, tokenize=False, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    f_ids = tok(full.rstrip("\n"), add_special_tokens=False)["input_ids"]
    n_p = len(p_ids)
    user_text = " ".join(x["content"] for x in msgs if x["role"] == "user").lower()
    schema_text = json.dumps(q["function"]).lower()
    with torch.no_grad():
        out = model(torch.tensor([f_ids]), output_hidden_states=True)
    hs = out.hidden_states  # 0 = embeddings, 1..28
    L = len(hs) - 1
    pos = torch.arange(n_p - 1, len(f_ids) - 1)
    final = out.logits[0, pos].argmax(-1)
    tops = []
    for l in range(1, L + 1):
        h = hs[l][0, pos]
        if l < L:
            h = norm(h)
        tops.append(head(h).argmax(-1))
    tops = torch.stack(tops)  # L x T
    same = (tops == final[None]).numpy()
    for t in range(len(pos)):
        tgt = f_ids[n_p + t]
        if tgt != int(final[t]):
            continue  # 温度 0 で書いたのに一致しない位置 (エンジンの数値差) は外す
        s = tok.decode([tgt])
        st = s.strip().lower()
        if not st or all(c in '{}[]":,<>/_|' for c in st) or st in ("tool_call", "name", "arguments") or (len(st) > 1 and st in schema_text and st not in user_text):
            kind = "fixed"
        elif len(st) >= 1 and st in user_text:
            kind = "copy"
        else:
            kind = "choice"
        col = same[:, t]
        ex = L
        for l in range(L - 1, -1, -1):
            if col[l]:
                ex = l + 1
            else:
                break
        stats[kind].append(ex)
        okstats[(kind, r["ok"])].append(ex)
    if i % 25 == 0:
        print(i, {k: (len(v), round(float(np.mean(v)), 1)) for k, v in stats.items()}, flush=True)

res = {"split": split, "rows": len(rows), "layers": L,
       "by_kind": {k: {"n": len(v), "mean_exit": float(np.mean(v)), "median": float(np.median(v)),
                       "pct_by_layer": {str(x): float(np.mean(np.array(v) <= x)) for x in (8, 12, 16, 20, 24, 27)}} for k, v in stats.items()},
       "by_kind_ok": {"%s_%s" % k: {"n": len(v), "mean_exit": float(np.mean(v))} for k, v in okstats.items()}}
os.makedirs(os.path.dirname(sys.argv[2]), exist_ok=True)
json.dump(res, open(sys.argv[2], "w"), ensure_ascii=False, indent=1)
print(json.dumps(res, ensure_ascii=False, indent=1))
