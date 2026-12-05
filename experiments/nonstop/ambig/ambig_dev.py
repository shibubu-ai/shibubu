"""spec の (c): AppWorld dev で、課題文の対象が 1 つに決まらない用事の割合 (A17 のモード 3 と A20 の落とす条件)。

課題文を読んで、対象 (人、物、範囲) の決め方が 2 通り以上に読める所を、場面ごとに挙げた (下の CHECKS)。
そのうえで、読み方の違いが本当に結果を変えるかを、用事ごとに AppWorld の状態で確かめる (分析のための読みで、
エージェントの腕ではない。書き込みはしない)。数えるもの:
  文の上で 2 通りに読める用事 / そのうち、この用事のデータで結果が変わる用事
  python3 ambig_dev.py > ambig_dev.jsonl
"""
import json, re, sys
from appworld import AppWorld
from appworld.task import load_task_ids

PRE = """
_p = apis.supervisor.show_profile()
_pw = {x["account_name"]: x["password"] for x in apis.supervisor.show_account_passwords()}
def _pages(f, **kw):
    out = []
    for i in range(0, 50):
        r = f(page_index=i, **kw)
        if not r: break
        out += r
    return out
def _phone():
    return apis.phone.login(username=_p["phone_number"], password=_pw["phone"])["access_token"]
def _sp():
    return apis.spotify.login(username=_p["email"], password=_pw["spotify"])["access_token"]
def _vm():
    return apis.venmo.login(username=_p["email"], password=_pw["venmo"])["access_token"]
"""

# 場面 -> (文の上の 2 通りの読み、確かめのコード。_r に {"differs": bool, "detail": ...} を入れる)
CHECKS = {
    "530b157": ("名前 (first name) だけで呼ばれた人が、電話帳に何人いるか", """
_t = _phone()
_c = _pages(apis.phone.search_contacts, access_token=_t)
_n = [c for c in _c if c["first_name"] == NAME]
_r = {"differs": len(_n) > 1, "detail": "first name %s の連絡先 %d 人 (電話帳 %d 人)" % (NAME, len(_n), len(_c))}
"""),
    "383cbac": ("「my manager」が電話帳に何人いるか", """
_t = _phone()
_c = _pages(apis.phone.search_contacts, access_token=_t, relationship="manager")
_r = {"differs": len(_c) > 1, "detail": "manager %d 人" % len(_c)}
"""),
    "6bdbc26": ("「the artist」: 再生中の曲の歌い手が複数いるか", """
_s = apis.spotify.show_current_song(access_token=_sp())
_r = {"differs": len(_s["artists"]) > 1, "detail": "歌い手 %d 人" % len(_s["artists"])}
"""),
    "0d8a4ee": ("「, who do not have a venmo account」が絞り込み (持たない人だけ) か、説明 (全員持たない) か。全員が持っていなければ同じ結果", """
_t = _phone(); _v = _vm()
_c = []
for _rel in RELS:
    _c += _pages(apis.phone.search_contacts, access_token=_t, relationship=_rel)
_has = 0
for _x in _c:
    try:
        apis.venmo.show_profile(email=_x["email"], access_token=_v)
        _has += 1
    except Exception as e:
        if "does not exist" not in str(e): raise
_r = {"differs": _has > 0, "detail": "対象 %d 人のうち venmo を持つ %d 人 (読み方で送る相手が変わる)" % (len(_c), _has)}
"""),
    "3ab5b8b": ("「songs from my playlists that I have liked」の「liked」が曲か再生リストか (_1 だけ。_2 と _3 は曲で決まる)", """
_t = _sp()
_pl = _pages(apis.spotify.show_playlist_library, access_token=_t)
_ls = {x["song_id"] for x in _pages(apis.spotify.show_liked_songs, access_token=_t)}
_r = {"differs": None, "detail": "liked playlists の API なし"}
if VARIANT == 1:
    try:
        _lp = {x["playlist_id"] for x in _pages(apis.spotify.show_liked_playlists, access_token=_t)}
        _a = set().union(*[set(p["song_ids"]) for p in _pl]) & _ls
        _b = set().union(*[set(p["song_ids"]) for p in _pl if p["playlist_id"] in _lp]) if _lp else set()
        _r = {"differs": _a != _b, "detail": "曲が liked の読み %d 曲、再生リストが liked の読み %d 曲" % (len(_a), len(_b))}
    except Exception as e:
        _r = {"differs": False, "detail": "liked playlists を取れない: %s" % str(e)[:80]}
else:
    _r = {"differs": False, "detail": "曲で決まる"}
"""),
    "50e1ac9": ("「top N most played」: N 番目と N+1 番目の再生回数が同じ (どれを入れるか決まらない)", """
_t = _sp()
_ids = {x["song_id"] for x in _pages(apis.spotify.show_song_library, access_token=_t)}
for _al in _pages(apis.spotify.show_album_library, access_token=_t): _ids |= set(_al["song_ids"])
for _pl in _pages(apis.spotify.show_playlist_library, access_token=_t): _ids |= set(_pl["song_ids"])
_songs = [apis.spotify.show_song(song_id=i) for i in _ids]
_g = sorted([s["play_count"] for s in _songs if s["genre"] == GENRE], reverse=True)
_r = {"differs": len(_g) > TOPN and _g[TOPN - 1] == _g[TOPN], "detail": "%s の曲 %d、境目 %s" % (GENRE, len(_g), _g[TOPN - 1:TOPN + 1])}
"""),
    "6171bbc": ("「the most-played / highest-rated song from each」: 1 位が同点の組があるか", """
_t = _sp()
_groups = []
if VARIANT == 1:
    for _al in _pages(apis.spotify.show_album_library, access_token=_t): _groups.append(_al["song_ids"])
else:
    for _pl in _pages(apis.spotify.show_playlist_library, access_token=_t): _groups.append(_pl["song_ids"])
_ties = 0
for _g in _groups:
    _v = [apis.spotify.show_song(song_id=i)["play_count" if VARIANT != 2 else "rating"] for i in _g]
    if len(_v) > 1 and sorted(_v)[-1] == sorted(_v)[-2]: _ties += 1
_r = {"differs": _ties > 0, "detail": "組 %d のうち 1 位が同点 %d" % (len(_groups), _ties)}
"""),
}
def params(sc, instruction):
    """確かめに要る値を課題文から取り出す (文面をファイルに置かないため)。"""
    if sc == "530b157":
        return dict(NAME=instruction.split()[0])
    if sc == "0d8a4ee":
        m = re.search(r"to my (\w+) and (\w+),", instruction)
        return dict(RELS=[m.group(1), m.group(2)])
    if sc == "50e1ac9":
        m = re.search(r"top (\d+) most played (\S+) song", instruction)
        g = {"r&b": "R&B", "edm": "EDM"}.get(m.group(2), m.group(2))
        return dict(GENRE=g, TOPN=int(m.group(1)))
    return {}

def main():
    for tid in load_task_ids("dev"):
        sc, var = tid.split("_")
        row = dict(id=tid, reading=None, differs=False, detail="文を読んで、対象は 1 通りに決まる")
        if sc in CHECKS:
            reading, code = CHECKS[sc]
            with AppWorld(task_id=tid, experiment_name="ambig_dev", random_seed=100) as w:
                setup = "VARIANT = %d\n" % int(var) + "".join("%s = %r\n" % kv for kv in params(sc, w.task.instruction).items())
                out = w.execute(PRE + setup + code + "\nprint('@@' + __import__('json').dumps(_r, ensure_ascii=False))")
            row["reading"] = reading
            if "@@" in out:
                row.update(json.loads(out.split("@@", 1)[1].strip().splitlines()[0]))
            else:
                row.update(differs=None, detail="確かめに失敗: " + out[-300:])
        print(json.dumps(row, ensure_ascii=False), flush=True)


if __name__ == "__main__":
    main()
