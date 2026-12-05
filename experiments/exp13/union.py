# SPEC M13 の見積もり: 続く n トークンで選ばれる専門家の和集合が、1 トークン分 (8 個) の何倍か。実験 8 の記録 (Qwen3-30B-A3B) から数える
import numpy as np, sys
L, K, E = 48, 8, 128
for path in sys.argv[1:]:
    a = np.fromfile(path, dtype=np.uint16); T = a.size // (L * K); a = a[:T * L * K].reshape(T, L, K)
    row = []
    for n in [1, 2, 3, 4, 5, 8]:
        m = (T // n) * n
        b = a[:m].reshape(T // n, n, L, K).transpose(0, 2, 1, 3).reshape(T // n, L, n * K)
        oh = np.zeros((T // n, L, E), bool); np.put_along_axis(oh, b.astype(np.int64), True, axis=2)
        row.append(f"{n}:{oh.sum(2).mean() / K:.2f}x")
    print(path, T, " ".join(row))
