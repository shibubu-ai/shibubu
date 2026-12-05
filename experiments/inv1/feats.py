"""I1/I2: gen.jsonl の各行について、同じモデル (transformers 版 Qwen3-0.6B) に
[依頼 + 書いた返事] を 1 回だけ通し、次を保存する。
  - 依頼を読み終えた位置 (返事の 1 文字目の直前) の隠れ状態: I2 (書く前の見込み)
  - 返事の最後 (<|im_end|> の位置) の隠れ状態: I1 (書いた後の見込み)
  - 比べる基準: 返事のトークンの対数確率の平均と最小 (よく使われる「自信」の値)
層は LAYERS の各層の出力。

python3 experiments/inv1/feats.py experiments/inv1/out/gen.jsonl experiments/inv1/out/feats.npz
"""
import json, os, sys
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import bfcl

MODEL = os.path.expanduser(os.environ.get("INV_HF_MODEL", "~/w/models/Qwen3-0.6B"))
LAYERS = [4, 8, 12, 16, 20, 24, 28]
torch.set_num_threads(int(os.environ.get("INV_THREADS", "4")))
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float32)
model.eval()

qmap = {q["id"]: q for s in bfcl.SUBSETS for q in bfcl.load(s)}
rows = [json.loads(l) for l in open(sys.argv[1])]
limit = int(os.environ.get("INV_LIMIT", "0")) or len(rows)
rows = rows[:limit]
H_pre, H_post, LP, keys = [], [], [], []


def clean(msg):
    m = {"role": "assistant", "content": msg.get("content") or ""}
    if msg.get("tool_calls"):
        m["tool_calls"] = [{"type": "function", "function": {"name": t["function"]["name"], "arguments": t["function"]["arguments"]}}
                           for t in msg["tool_calls"]]
    return m


import copy, collections
groups = collections.OrderedDict()
for r in rows:
    groups.setdefault(r["id"], []).append(r)
OUT = sys.argv[2]
done_parts = []
part, part_no = [], 0


def flush():
    global part, part_no
    if part:
        pp = OUT + ".part%03d.npz" % part_no
        np.savez_compressed(pp, pre=np.stack([x[0] for x in part]), post=np.stack([x[1] for x in part]),
                            lp=np.array([x[2] for x in part], dtype=np.float32), ids=np.array([x[3] for x in part]), reps=np.array([x[4] for x in part]))
        part_no += 1; part = []


# 依頼は問題ごとに 1 回だけ読み (KV を作る)、返事 4 つはその続きとして読む (同じ計算、4 倍ほど速い)
for gi, (qid_, rs) in enumerate(groups.items()):
    pp = OUT + ".part%03d.npz" % (gi // 100)
    if os.path.exists(pp) and gi % 100 != 0:
        continue
    if os.path.exists(pp):
        part_no = gi // 100 + 1
        continue
    q = qmap[qid_]
    msgs = q["question"][0]
    tools = bfcl.to_openai_tools(q["function"])
    prompt = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    p_ids = tok(prompt, add_special_tokens=False)["input_ids"]
    n_p = len(p_ids)
    with torch.no_grad():
        po = model(torch.tensor([p_ids]), output_hidden_states=True, use_cache=True)
    pre = np.stack([po.hidden_states[L][0, -1].numpy() for L in LAYERS]).astype(np.float16)
    last_logit = po.logits[0, -1]
    for r in rs:
        full = tok.apply_chat_template(msgs + [clean(r["msg"])], tools=tools, tokenize=False, enable_thinking=False)
        f_ids = tok(full.rstrip("\n"), add_special_tokens=False)["input_ids"]
        if f_ids[:n_p] != p_ids:
            f_ids = p_ids + tok((r["msg"].get("content") or "") + "<|im_end|>", add_special_tokens=False)["input_ids"]
        cont = f_ids[n_p:]
        with torch.no_grad():
            o = model(torch.tensor([cont]), past_key_values=copy.deepcopy(po.past_key_values), output_hidden_states=True, use_cache=True)
        post = np.stack([o.hidden_states[L][0, -1].numpy() for L in LAYERS]).astype(np.float16)
        logits = torch.cat([last_logit[None], o.logits[0, :-1]], 0)
        lp = torch.log_softmax(logits.float(), -1)[torch.arange(len(cont)), torch.tensor(cont)].numpy()
        part.append((pre, post, [float(lp.mean()), float(lp.min()), float(len(lp))], r["id"], r["rep"]))
    if gi % 100 == 99:
        flush()
        print(gi + 1, flush=True)
flush()
parts = sorted(x for x in os.listdir(os.path.dirname(OUT) or ".") if x.startswith(os.path.basename(OUT) + ".part"))
D = [np.load(os.path.join(os.path.dirname(OUT) or ".", x)) for x in parts]
H_pre = np.concatenate([d["pre"] for d in D]); H_post = np.concatenate([d["post"] for d in D])
LP = np.concatenate([d["lp"] for d in D]); keys = list(zip(np.concatenate([d["ids"] for d in D]).tolist(), np.concatenate([d["reps"] for d in D]).tolist()))
np.savez_compressed(sys.argv[2], pre=H_pre, post=H_post, lp=LP,
                    ids=np.array([k[0] for k in keys]), reps=np.array([k[1] for k in keys]), layers=np.array(LAYERS))
print("saved", len(keys))
