"""複数のエージェントが順番に動く仕事を作る: 会話を CHUNK トークンずつ順に回す。
出力: OUT.topk / OUT.pred_gate / OUT.pred_trans / OUT.pred_prev / OUT.switch (「位置 エージェント番号」)
  python3 make_inter.py TRACE_DIR OUT CHUNK name1 name2 ...
"""
import sys, json, os
import numpy as np
d, out, chunk, names = sys.argv[1], sys.argv[2], int(sys.argv[3]), sys.argv[4:]
L, K = 48, 8
suf = ['.topk', '.pred_gate', '.pred_trans', '.pred_prev']
data = {n: {s: np.fromfile(f'{d}/{n}{s}', np.uint16).reshape(-1, L, K) for s in suf if os.path.exists(f'{d}/{n}{s}')} for n in names}
idx = {n: 0 for n in names}; parts = {s: [] for s in suf}; sw = []; pos = 0
while any(idx[n] < len(data[n]['.topk']) for n in names):
    for a, n in enumerate(names):
        i = idx[n]; T = len(data[n]['.topk'])
        if i >= T: continue
        j = min(T, i + chunk); sw.append((pos, a))
        for s in suf:
            if s in data[n]: parts[s].append(data[n][s][i:j])
        pos += j - i; idx[n] = j
for s in suf:
    if parts[s]: np.concatenate(parts[s]).tofile(out + s)
open(out + '.switch', 'w').write(''.join(f'{p} {a}\n' for p, a in sw))
print(out, pos, 'tokens', len(sw), 'switches')
