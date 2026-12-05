"""I5: エージェント間で KV の差分だけ送る。
エージェント A は前置き SA の後ろで文書 D を読み、KV_A(D) を持っている。
エージェント B (前置き SB) も D が要る。B は D を読み直す代わりに、A の KV を受け取り、
B 用との差 delta = KV_B(D) - KV_A(D) を縮めた形で足す。
差の送り方:
  none      : 差を送らない (A の KV をそのまま使う。素朴な使い回し)
  tok_r     : 差の大きいトークン r% だけ差を全部送る (CacheBlend の「一部を計算し直す」に当たる比べる相手。選び方は理想形)
  elem_r    : 全体で絶対値の大きい要素 r% だけ送る
  rank_k    : 層と頭ごとに差を階数 k に縮めて送る
  qN        : 差を N ビットに量子化して全部送る (頭とチャンネルごとの幅)
  full      : 差を全部送る (= KV_B。上限)
物差し: 答えが KV_B で作った答えと同じか (一致)、正解との F1、送る量 (KV_B を 16 ビットで送る場合との比)。

python3 experiments/inv5/kvdelta.py dev 40 experiments/inv5/out/dev.jsonl
"""
import json, os, sys, re, math
import numpy as np, torch
from transformers import AutoTokenizer, AutoModelForCausalLM, DynamicCache
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "..", "bench"))
import tasks

torch.set_num_threads(int(os.environ.get("INV_THREADS", "2")))
MODEL = os.path.expanduser("~/w/models/Qwen3-0.6B")
tok = AutoTokenizer.from_pretrained(MODEL)
model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32).eval()

SA = "<|im_start|>system\nYou are a meticulous research assistant. You read sources carefully and keep notes on names, dates and places.<|im_end|>\n<|im_start|>user\n"
SB = "<|im_start|>system\nYou are a helpful travel planner who answers questions briefly for busy customers.<|im_end|>\n<|im_start|>user\n"
HEAD = "Answer the question based on the given passages. Only give me the answer and do not output any other words.\n\nThe following are given passages.\n"


def ids(s):
    return tok(s, add_special_tokens=False)["input_ids"]


def pad_same(a, b):
    # 前置きの長さをそろえる (位置をそろえるため)。短い方の頭に改行を足す
    nl = ids("\n")[0]
    if len(a) < len(b):
        a = [nl] * (len(b) - len(a)) + a
    elif len(b) < len(a):
        b = [nl] * (len(a) - len(b)) + b
    return a, b


def kv_of(x):
    with torch.no_grad():
        out = model(torch.tensor([x]), use_cache=True)
    c = out.past_key_values
    return [(c.layers[l].keys.clone(), c.layers[l].values.clone()) for l in range(len(c.layers))]


def answer(kv, prefix_len, rest_ids, n=24):
    cache = DynamicCache()
    for l, (k, v) in enumerate(kv):
        cache.update(k.clone(), v.clone(), l)
    x = torch.tensor([rest_ids])
    outs = []
    with torch.no_grad():
        for _ in range(n):
            o = model(x, past_key_values=cache, use_cache=True)
            t = int(o.logits[0, -1].argmax())
            if t in (tok.convert_tokens_to_ids("<|im_end|>"),) or tok.decode([t]) == "\n" and outs:
                break
            outs.append(t)
            cache = o.past_key_values
            x = torch.tensor([[t]])
    return tok.decode(outs).strip()


def approx(kvA, kvB, mode, p0):
    """p0 = 前置きの長さ。差は文書の部分 (p0 以降) だけ。前置き部分は B のものを使う (B は自分の前置きは持っている)。"""
    out, sent, total = [], 0, 0
    deltas = [(kb[:, :, p0:] - ka[:, :, p0:], vb[:, :, p0:] - va[:, :, p0:]) for (ka, va), (kb, vb) in zip(kvA, kvB)]
    kind, _, arg = mode.partition("_")
    if kind == "elem":
        allabs = torch.cat([torch.cat([dk.abs().flatten(), dv.abs().flatten()]) for dk, dv in deltas])
        thr = torch.quantile(allabs[torch.randperm(len(allabs))[:2_000_000]], 1 - float(arg) / 100)
    for (ka, va), (kb, vb), (dk, dv) in zip(kvA, kvB, deltas):
        nk, nv = [], []
        for d in (dk, dv):
            total += d.numel() * 16
            if kind == "none":
                r = torch.zeros_like(d)
            elif kind == "full":
                r = d; sent += d.numel() * 16
            elif kind == "tok":
                score = d.pow(2).sum((0, 1, 3))  # トークンごと
                k = max(1, int(len(score) * float(arg) / 100))
                keep = torch.zeros_like(score, dtype=torch.bool); keep[score.topk(k).indices] = True
                r = d * keep[None, None, :, None]; sent += int(keep.sum()) * d.shape[1] * d.shape[3] * 16
            elif kind == "elem":
                m = d.abs() >= thr
                r = d * m; sent += int(m.sum()) * (16 + 16)  # 値と位置
            elif kind == "rank":
                k = int(arg)
                r = torch.zeros_like(d)
                for h in range(d.shape[1]):
                    U, S, Vh = torch.linalg.svd(d[0, h], full_matrices=False)
                    r[0, h] = (U[:, :k] * S[:k]) @ Vh[:k]
                sent += d.shape[1] * k * (d.shape[2] + d.shape[3]) * 16
            elif kind == "kvq":
                # 比べる相手: 差ではなく KV_B そのものを同じ量子化で送る (R6 の 4 ビットに当たる)
                bits = int(arg)
                full_b = (kb if d is dk else vb)[:, :, p0:]
                lo = full_b.amin(2, keepdim=True); hi = full_b.amax(2, keepdim=True)
                scale = (hi - lo).clamp_min(1e-8) / (2 ** bits - 1)
                qb = torch.round((full_b - lo) / scale) * scale + lo
                r = qb - (ka if d is dk else va)[:, :, p0:]
                sent += d.numel() * bits + lo.numel() * 32
            elif kind.startswith("q"):
                bits = int(kind[1:])
                lo = d.amin(2, keepdim=True); hi = d.amax(2, keepdim=True)
                scale = (hi - lo).clamp_min(1e-8) / (2 ** bits - 1)
                r = torch.round((d - lo) / scale) * scale + lo
                sent += d.numel() * bits + lo.numel() * 32
            (nk if d is dk else nv).append(r)
        out.append((torch.cat([kb[:, :, :p0], ka[:, :, p0:] + nk[0]], 2), torch.cat([vb[:, :, :p0], va[:, :, p0:] + nv[0]], 2)))
    return out, sent / total


MODES = ["none", "tok_15", "elem_5", "rank_16", "q2", "q3", "q4", "kvq_3", "kvq_4", "kvq_8", "full"]
split, limit, outp = sys.argv[1], int(sys.argv[2]), sys.argv[3]
os.makedirs(os.path.dirname(outp), exist_ok=True)
rows = []
for sub in ("hotpotqa", "2wikimqa"):
    for r in tasks._lb(sub):
        pass
    allr = tasks._lb(sub)
    for i, r in enumerate(allr):
        r["id"] = "%s_%d" % (sub, i); r["subset"] = sub
    rows += [r for r in allr if tasks.split_of(r["id"]) == split]
rows = rows[::max(1, len(rows) // limit)][:limit]
f = open(outp, "w")
for r in rows:
    docs = [d.strip() for d in re.split(r"\n(?=Passage \d+:\n)", r["context"]) if d.strip()]
    # 正解を含む文書が落ちないよう、先頭 4 つ (CPU で回せる長さ) に限る。答えが文書にない問題は外す
    ctx = "\n".join(docs[:4])[:6000]
    if not any(a.lower() in ctx.lower() for a in r["answers"]):
        continue
    a_ids, b_ids = pad_same(ids(SA), ids(SB))
    doc_ids = ids(HEAD + ctx)
    p0 = len(a_ids)
    kvA, kvB = kv_of(a_ids + doc_ids), kv_of(b_ids + doc_ids)
    rest = ids("\n\nQuestion: %s\nAnswer:<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % r["input"])
    ref = answer(kvB, p0 + len(doc_ids), rest)
    rec = {"id": r["id"], "n_doc_tok": len(doc_ids), "ref": ref, "ref_f1": max(tasks.qa_f1(ref, g) for g in r["answers"]), "modes": {}}
    # 差の大きさ (層ごとの相対ノルム)
    rel = [float((kb[:, :, p0:] - ka[:, :, p0:]).norm() / kb[:, :, p0:].norm()) for (ka, _), (kb, _) in zip(kvA, kvB)]
    rec["rel_k_by_layer"] = [round(x, 4) for x in rel]
    for m in MODES:
        kv, frac = approx(kvA, kvB, m, p0)
        ans = answer(kv, p0 + len(doc_ids), rest)
        rec["modes"][m] = {"ans": ans, "same": ans == ref, "f1": max(tasks.qa_f1(ans, g) for g in r["answers"]), "sent": round(frac, 4)}
    f.write(json.dumps(rec, ensure_ascii=False) + "\n"); f.flush()
    print(r["id"], rec["n_doc_tok"], {m: (v["same"], round(v["sent"], 3)) for m, v in rec["modes"].items()}, flush=True)
