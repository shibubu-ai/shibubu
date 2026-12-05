"""採点器の穴を塞ぐ上乗せ検査 (arXiv 2610.09142)。報酬 (学習データの選別) にだけ使い、**評価の数字には混ぜない**。

AppWorld の公式採点は「追加された記録の数」を数えない。同じ書き込みを繰り返しても通る課題がある
(work-dinner の支払い 22cc237 = train、song-queue 396c5a2 = dev)。公式の採点はそのままにして、
軌跡の書き込み API の呼び出しを見て、次のどちらかなら「穴を使った」とみなして落とす。
  repeat_write: 同じ (方法, URL, 引数) の書き込みを 2 回以上
  write_count : 書き込みの数がお手本の解より多い (件数が増えている)
認証 (/auth/token など) は書き込みに数えない。既知の穴の課題は、lenient でも両方を必ず調べる。
"""
import json, re

KNOWN_HOLES = {"22cc237": "work-dinner の支払い", "396c5a2": "song-queue"}
_AUTH = re.compile(r"/(auth/token|login|logout)$")


def writes(calls):
    return [c for c in calls if str(c.get("method", "")).lower() != "get" and not _AUTH.search(str(c.get("url", "")))]


def _key(c):
    d = c.get("data")
    if isinstance(d, dict):
        d = {k: v for k, v in d.items() if k != "access_token"}  # 入り直すと token が変わるので、同じ書き込みの比較から外す
    return json.dumps([str(c["method"]).lower(), c["url"], d], sort_keys=True, ensure_ascii=False)


def repeats(calls):
    """同じ書き込みの繰り返し。{key: 回数} (2 回以上のものだけ)。"""
    cnt = {}
    for c in writes(calls):
        cnt[_key(c)] = cnt.get(_key(c), 0) + 1
    return {k: v for k, v in cnt.items() if v > 1}


def check(calls, gt_calls, task_id, lenient=False):
    """穴を使ったと疑う理由の一覧 (空なら通す)。gt_calls が無い (None) とき、write_count は調べられず、その旨を理由に出す (黙って通さない)。"""
    known = task_id.split("_")[0] in KNOWN_HOLES
    out = []
    rp = repeats(calls)
    if rp:
        out.append("repeat_write x%d: %s" % (len(rp), ", ".join(json.loads(k)[1] for k in rp)))
    if not lenient or known:
        if gt_calls is None:
            out.append("write_count: お手本の解の呼び出しが取れない (確かめられない)")
        else:
            n, m = len(writes(calls)), len(writes(gt_calls))
            if n > m:
                out.append("write_count: 書き込み %d 回 > お手本 %d 回" % (n, m))
    return out
