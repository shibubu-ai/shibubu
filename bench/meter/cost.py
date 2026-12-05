"""費用 (キャッシュ当たり込み)。単価は 100 万トークンあたりのドル。公開の価格表で要確認 (変わる)。
キャッシュの数え方 (Anthropic の既定): 読み出し = 入力単価 x 0.1、書き込み = 入力単価 x 1.25、それ以外の新しい入力 = x 1。
1 往復の入力 = 送った文脈の全部。前の往復の文脈 (入力 + 出力) がそのまま先頭に残っていれば、その分がキャッシュ当たり。
巻き戻し・縮め・差し替えで先頭が変わると、変わった所から後ろは当たらない (cache_read を 0 から数える)。"""

PRICES = {  # (入力, 出力)
    "opus-4.5": (5.0, 25.0),
    "sonnet-4.5": (3.0, 15.0),
    "haiku-4.5": (1.0, 5.0),
    "local": (0.0, 0.0),
}
CACHE_READ, CACHE_WRITE = 0.1, 1.25


def turn_usd(inp, out, cache_read, cache_write, price):
    """inp = 送った文脈の全部 (cache_read と cache_write を含む)。"""
    pin, pout = price
    fresh = max(0, inp - cache_read - cache_write)
    return (fresh * pin + cache_read * pin * CACHE_READ + cache_write * pin * CACHE_WRITE + out * pout) / 1e6


def split_cache(per_turn, rewinds=()):
    """per_turn = [(入力, 出力), ...] だけ分かっているとき、キャッシュ当たりを推定する。
    rewinds = 先頭が壊れた往復の番号 (1 始まり)。その往復は当たり 0、全部が書き込み。
    戻り値 = [(入力, 出力, cache_read, cache_write), ...]。実測 (llama-server の timings.cache_n など) があればそちらを使う。"""
    res, prev = [], 0
    for i, (inp, out) in enumerate(per_turn, 1):
        hit = 0 if i in rewinds else min(prev, inp)
        res.append((inp, out, hit, inp - hit))
        prev = inp + out
    return res


def task_usd(turns, price, cache=True):
    """turns = [(入力, 出力, cache_read, cache_write), ...]。cache=False ならキャッシュなしの数え方。"""
    if not cache:
        return sum(turn_usd(i, o, 0, 0, price) for i, o, _, _ in turns)
    return sum(turn_usd(i, o, r, w, price) for i, o, r, w in turns)
