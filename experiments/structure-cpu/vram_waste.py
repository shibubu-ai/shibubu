#!/usr/bin/env python3
"""順 4 (K9): 貼る塊の大きさごとの VRAM の無駄を計算する。GPU は使わない。

モデルの形は Hugging Face の config.json から (2026-12-01 に取得):
  Qwen3.5-27B: 64 層、普通の注意 16 層 (4 層に 1 層)、KV ヘッド 4 x 256 次元
               線形の層 48 層: 状態 = 48 ヘッド x 128 x 128 (f32) + 畳み込み 3 x 10240 (f32)
  Qwen3.5-4B : 32 層、普通の注意 8 層、KV ヘッド 4 x 256、線形 24 層 (32 ヘッド)
  Qwen3-0.6B : 28 層 すべて普通の注意、KV ヘッド 8 x 128
KV は f16 (2 バイト)。K と V は層ごとに別のテンソル (llama.cpp と同じ)。

並べ方:
  A テンソルごと: 各テンソル (層 x K/V) をエージェントごとに別の塊の列で持つ。
     使う量 = ceil(L * 1トークンの大きさ / C) * C をテンソルの数だけ
  B エージェントごと: 1 エージェントの全テンソルを 1 つの領域にまとめ、塊で丸める
     (層ごとに L 行ずつ並べる。注意の計算は層ごとの番地の表で引く)
  C 共有の池: 大きな塊を前もって取り、中を 16 トークンの区画で全員に配る (vLLM 型)
     無駄は区画の端数だけ。塊の大きさは丸めに効かない (池全体で 1 回だけ端数)
線形の層の状態はエージェントごとに固定の大きさ。A、B では状態も塊で丸める。
"""
import math, itertools, json, sys

MiB = 1 << 20
GiB = 1 << 30
MODELS = {
    # name: (attn_layers, kv_heads, head_dim, linear_layers, lin_v_heads, lin_k_heads, dk, dv, conv_k, weights_GiB)
    "Qwen3.5-27B": (16, 4, 256, 48, 48, 16, 128, 128, 4, 16.5),
    "Qwen3.5-4B":  (8, 4, 256, 24, 32, 16, 128, 128, 4, 2.7),
    "Qwen3-0.6B":  (28, 8, 128, 0, 0, 0, 0, 0, 0, 0.6),
}
CHUNKS = {"64KB": 64 << 10, "2MB": 2 * MiB, "32MB": 32 * MiB, "1GB": GiB}
VRAM = 24 * GiB
RESERVE = 1.5 * GiB  # 計算の作業領域とドライバの分 (見込み)


def shape(m):
    a, kvh, hd, nl, nv, nk, dk, dv, ck, w = MODELS[m]
    per_tensor_tok = kvh * hd * 2              # 1 テンソル 1 トークン (バイト)
    n_tensors = a * 2
    lin_layer = nv * dk * dv * 4 + (ck - 1) * (2 * nk * dk + nv * dv) * 4 if nl else 0
    return per_tensor_tok, n_tensors, nl, lin_layer, w


def used(m, L, scheme, C):
    t, n, nl, lin, _ = shape(m)
    need = L * t * n + nl * lin
    if scheme == "A":
        kv = n * math.ceil(L * t / C) * C
        st = nl * math.ceil(lin / C) * C if nl else 0
        return need, kv + st
    if scheme == "B":
        return need, math.ceil(need / C) * C
    if scheme == "C":
        blk = 16
        kv = n * math.ceil(L / blk) * blk * t
        return need, kv + nl * lin   # 状態は池から固定の区画で
    raise ValueError


def mix(seed=0, n=64):
    # AppWorld dev の記録 (4B、ReAct) の読んだ量は 1 歩あたり 3.4k〜8k トークン。
    # 長く走る仕事と短い仕事が混ざる想定で 1k〜32k を対数一様に置く (決め打ち、乱数の種で再現)
    import random
    r = random.Random(seed)
    return [int(2 ** r.uniform(10, 15)) for _ in range(n)]


def table():
    rows = []
    for m in MODELS:
        t, n, nl, lin, w = shape(m)
        for L in (1024, 8192, 32768):
            for s, (cn, C) in itertools.product("ABC", CHUNKS.items()):
                if s == "C" and cn != "2MB":
                    continue
                need, u = used(m, L, s, C)
                rows.append(dict(model=m, L=L, scheme=s, chunk=cn if s != "C" else "any",
                                 need_MiB=round(need / MiB, 1), used_MiB=round(u / MiB, 1),
                                 waste_pct=round(100 * (u - need) / u, 1)))
    return rows


def fit():
    """4090 24GB に何エージェント入るか (混ぜた長さ)。"""
    out = []
    lens = mix()
    for m in MODELS:
        w = MODELS[m][-1]
        free = VRAM - w * GiB - RESERVE
        for s, (cn, C) in itertools.product("ABC", CHUNKS.items()):
            if s == "C" and cn != "2MB":
                continue
            tot = 0; k = 0; need_tot = 0
            for L in itertools.cycle(lens):
                need, u = used(m, L, s, C)
                if tot + u > free:
                    break
                tot += u; need_tot += need; k += 1
                if k > 10000:
                    break
            out.append(dict(model=m, scheme=s, chunk=cn if s != "C" else "any", free_GiB=round(free / GiB, 2),
                            agents=k, waste_pct=round(100 * (tot - need_tot) / max(tot, 1), 1)))
    return out


if __name__ == "__main__":
    for m in MODELS:
        t, n, nl, lin, w = shape(m)
        print(f"{m}: KV 1 トークン {t*n/1024:.0f} KiB ({n} テンソル x {t} B)、線形の状態 {nl*lin/MiB:.1f} MiB/エージェント、重み {w} GiB")
    print("\n# 1 エージェントの使う量と無駄")
    print("| モデル | 長さ | 並べ方 | 塊 | 要る MiB | 使う MiB | 無駄 % |")
    print("|---|---|---|---|---|---|---|")
    for r in table():
        print(f"| {r['model']} | {r['L']} | {r['scheme']} | {r['chunk']} | {r['need_MiB']} | {r['used_MiB']} | {r['waste_pct']} |")
    print("\n# 24GB に入るエージェント数 (長さ 1k〜32k を対数一様に混ぜる、作業領域 1.5GiB を引く)")
    print("| モデル | 並べ方 | 塊 | 空き GiB | 入る数 | 無駄 % |")
    print("|---|---|---|---|---|---|")
    for r in fit():
        print(f"| {r['model']} | {r['scheme']} | {r['chunk']} | {r['free_GiB']} | {r['agents']} | {r['waste_pct']} |")
