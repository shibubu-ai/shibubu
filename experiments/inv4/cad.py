"""I4: 道具呼び出しを、対照の書き方で書く。
各トークンで、ふつうの見込み (道具の定義 + 依頼) と、依頼を抜いた見込み (道具の定義だけ) の差を強める:
  logit = (1 + a) * logit(全部) - a * logit(依頼なし)
依頼に根ざした値 (写す値、呼ぶかどうか) を選ばせ、道具の定義だけから出る作り話を減らす狙い。
a = 0 がふつうの貪欲 (同じ transformers の中で比べる)。

python3 experiments/inv4/cad.py dev 20 "0,0.5,1" experiments/inv4/out/dev.jsonl
"""
import json, os, re, sys
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import bfcl, tasks

torch.set_num_threads(int(os.environ.get("INV_THREADS", "2")))
MODEL = os.path.expanduser("~/w/models/Qwen3-0.6B")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()
END = tok.convert_tokens_to_ids("<|im_end|>")


def prompt_ids(msgs, tools):
    s = tok.apply_chat_template(msgs, tools=tools, add_generation_prompt=True, tokenize=False, enable_thinking=False)
    return tok(s, add_special_tokens=False)["input_ids"]


def gen(full, empty, a, n=200):
    cf, ce = DynamicCache(), DynamicCache()
    xf, xe = torch.tensor([full]), torch.tensor([empty])
    out = []
    with torch.no_grad():
        for _ in range(n):
            lf = model(xf, past_key_values=cf, use_cache=True).logits[0, -1]
            if a:
                le = model(xe, past_key_values=ce, use_cache=True).logits[0, -1]
                # 対照は、ふつうの見込みで上位にある候補の中だけで行う (CAD の妥当性の制約と同じ考え)
                lp = torch.log_softmax(lf, -1)
                ok = lp >= lp.max() + torch.log(torch.tensor(0.1))
                l = torch.where(ok, (1 + a) * lf - a * le, torch.tensor(-1e9))
            else:
                l = lf
            t = int(l.argmax())
            if t == END:
                break
            out.append(t)
            xf = xe = torch.tensor([[t]])
    return tok.decode(out)


def parse(text):
    calls = []
    for m in re.finditer(r"<tool_call>\s*(\{.*?\})\s*</tool_call>", text, re.S):
        try:
            j = json.loads(m.group(1))
            calls.append({j["name"]: j.get("arguments", {})})
        except Exception:
            pass
    return calls


split, per, alphas, outp = sys.argv[1], int(sys.argv[2]), [float(x) for x in sys.argv[3].split(",")], sys.argv[4]
os.makedirs(os.path.dirname(outp), exist_ok=True)
leak = tasks.BFCL.leak()
f = open(outp, "w")
tot = {a: [0, 0] for a in alphas}
for sub in os.environ.get("INV_SUBSETS", ",".join(bfcl.SUBSETS)).split(","):
    qs = tasks.pick(bfcl.load(sub), split, per, leak)
    for q in qs:
        msgs, tools = q["question"][0], bfcl.to_openai_tools(q["function"])
        full = prompt_ids(msgs, tools)
        empty = prompt_ids([dict(m, content="") if m["role"] == "user" else m for m in msgs], tools)
        rec = {"id": q["id"], "sub": sub}
        for a in alphas:
            text = gen(full, empty, a)
            ok, why = bfcl.score(q, parse(text))
            rec[str(a)] = {"ok": ok, "why": why, "text": text[:300]}
            tot[a][0] += ok; tot[a][1] += 1
        f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
        print(q["id"], {a: rec[str(a)]["ok"] for a in alphas}, {a: "%d/%d" % tuple(v) for a, v in tot.items()}, flush=True)
