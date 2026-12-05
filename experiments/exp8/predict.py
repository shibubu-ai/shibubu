"""次の層の専門家を先に当てる予測を作り、当たり率を測る。
予測の出力は moe_sim の --prefetch pred に渡す .pred (形は .topk と同じ [T][L][K]、層 l+1 の行に「層 l の時点での予測」)。

予測のやり方:
  gate : 層 l の MoE 入力 (ffn_norm 後) を層 l+1 の正規化の重みに掛け替え、層 l+1 の振り分け器 (ffn_gate_inp) に通す (ProMoE / Pre-gated MoE 型)
  trans: 別の会話で数えた「層 l で e が選ばれたとき層 l+1 で e' が選ばれる」回数から当てる (学習なし)
  prev : 1 つ前のトークンの層 l+1 と同じ
使い方: python3 predict.py MODEL.gguf OUTDIR name1 name2 ...   (OUTDIR/name.topk, name.norm, name.json)
"""
import sys, json, os
import numpy as np
sys.path.insert(0, '/home/user/llama.cpp/gguf-py')
from gguf import GGUFReader

model, d, names = sys.argv[1], sys.argv[2], sys.argv[3:]
r = GGUFReader(model)
T_ = {t.name: t for t in r.tensors}
meta = json.load(open(f'{d}/{names[0]}.json')); L, K, D = meta['n_layer'], meta['k'], meta['n_embd']
def f32(name):
    t = T_[name]; a = np.array(t.data)
    assert a.dtype in (np.float32, np.float16), (name, t.tensor_type)
    return a.astype(np.float32)
Wg = [f32(f'blk.{l}.ffn_gate_inp.weight') for l in range(L)]   # [E, D]
Wn = [f32(f'blk.{l}.ffn_norm.weight') for l in range(L)]       # [D]
E = Wg[0].shape[0]

def load(n):
    m = json.load(open(f'{d}/{n}.json')); T = m['n_tokens']
    tk = np.fromfile(f'{d}/{n}.topk', dtype=np.uint16).reshape(T, L, K)
    nm = np.memmap(f'{d}/{n}.norm', dtype=np.float16, mode='r', shape=(T, L, D)) if os.path.exists(f'{d}/{n}.norm') else None
    return tk, nm

def recall(pred, tk, kk, start=1):
    # pred: [T, L, >=kk] 、層 1..L-1 で、本当の K 個のうち予測上位 kk に入った割合
    hit = 0; tot = 0
    for l in range(start, L):
        p = pred[:, l, :kk]; t = tk[:, l, :]
        hit += (p[:, :, None] == t[:, None, :]).any(1).sum(); tot += t.size
    return hit / tot

data = {n: load(n) for n in names}
# 遷移の回数は調整用の会話 (環境変数 DEV、カンマ区切り) だけで数える。評価用の会話は数えない
DEVN = os.environ.get('DEV', ','.join(names)).split(',')
res = {}
for n in names:
    tk, nm = data[n]; T = tk.shape[0]
    out = {}
    # prev
    pv = np.zeros((T, L, K), np.uint16); pv[1:] = tk[:-1]; pv[0] = tk[0]
    out['prev'] = {kk: float(recall(pv, tk, kk)) for kk in (K,)}
    # trans: 他の会話で数える
    C = np.zeros((L, E, E), np.float64)
    for m in DEVN:
        if m == n or m not in data: continue
        t2 = data[m][0]
        for l in range(L - 1):
            a = t2[:, l, :]; b = t2[:, l + 1, :]
            np.add.at(C[l], (np.repeat(a, K, 1).ravel(), np.tile(b, (1, K)).ravel()), 1)
    pt = np.zeros((T, L, 2 * K), np.uint16)
    for l in range(L - 1):
        s = C[l][tk[:, l, :]].sum(1)  # [T, E]
        pt[:, l + 1] = np.argsort(-s, 1)[:, :2 * K]
    out['trans'] = {kk: float(recall(pt, tk, kk)) for kk in (K, 2 * K)}
    if nm is not None:
        pg = np.zeros((T, L, 2 * K), np.uint16)
        for l in range(L - 1):
            x = np.asarray(nm[:, l, :], dtype=np.float32) / Wn[l] * Wn[l + 1]
            s = x @ Wg[l + 1].T
            pg[:, l + 1] = np.argsort(-s, 1)[:, :2 * K]
        # 層 0 は当てようがないので本物を入れておく (moe_sim は l+1>=1 しか使わない)
        pg[:, 0, :K] = tk[:, 0]
        out['gate'] = {kk: float(recall(pg, tk, kk)) for kk in (K, 2 * K)}
        # 2 層先 / 4 層先を当てる (SSD から読む時間をもっと稼げる)
        for dist in (2, 4):
            pd = np.zeros((T, L, 2 * K), np.uint16); pd[:, :dist, :K] = tk[:, :dist]
            for l in range(L - dist):
                x = np.asarray(nm[:, l, :], dtype=np.float32) / Wn[l] * Wn[l + dist]
                pd[:, l + dist] = np.argsort(-(x @ Wg[l + dist].T), 1)[:, :2 * K]
            out[f'gate{dist}'] = {kk: float(recall(pd, tk, kk, dist)) for kk in (K, 2 * K)}
        np.ascontiguousarray(pg[:, :, :K]).tofile(f'{d}/{n}.pred_gate')
    np.ascontiguousarray(pt[:, :, :K]).tofile(f'{d}/{n}.pred_trans'); pv.tofile(f'{d}/{n}.pred_prev')
    res[n] = out
    print(n, json.dumps(out), flush=True)
json.dump(res, open(f'{d}/predict.json', 'w'), indent=1)
