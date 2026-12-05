"""H20c (SPEC 13 章 H20b の作り直し、spec 2 の形、2026-12-01): くり返しを「コードの塊」の単位で切る。

モデルが同じコードの塊 (前後の空白を除いて同じ文字列) を 3 回目に書いたら、OS は
  (a) そのコードを実行せず、前の実行の出力をそのまま返し、
  (b) その往復の出力に限り、ここまでの成果 (例外を出さずに終わった塊の出力の終わりの部分、新しい順に 5 つまで) を短くまとめて渡し直す。
一言の注意だけを返す H20b は、モデルが同じ呼び出しを続けて効かなかった (dev 6 件の 4ec8de5_1、MCPMark)。
どの腕にも重ねられるように、元の腕が書き換えたコード全体を if の中に字下げして入れる (AppWorld は io、sys、exec を許さない)。
用事の文面は使わない。数えるのはコードの文字列と実行の出力だけ。
"""
H20C_HEAD = r'''
try:
    _mur_h20c
except NameError:
    _mur_h20c = {"n": {}, "out": {}, "ok": {}, "cur": None, "print": print}
    def print(*a, **k):
        _mur_h20c["print"](*a, **k)
        if _mur_h20c["cur"] is not None and k.get("file") is None:
            _mur_h20c["cur"].append(k.get("sep", " ").join(str(x) for x in a))
_mur_key = " ".join(_MUR_CODE.split())
_mur_n = _mur_h20c["n"].get(_mur_key, 0) + 1
_mur_h20c["n"][_mur_key] = _mur_n
_mur_h20c["cur"] = None
if _mur_n >= 3:
    print("[Runtime: you wrote exactly the same code %d times. It was NOT run again. Its output last time was:]" % _mur_n)
    print("\n".join(_mur_h20c["out"].get(_mur_key, []))[-1500:])
    if _mur_h20c["ok"]:
        print("[Runtime: summary of what you have already obtained in this task (newest first, outputs of earlier code that ran without error, trimmed):]")
        for _mur_i, _mur_o in enumerate(list(_mur_h20c["ok"].values())[::-1][:5]):
            print("- (%d) %s" % (_mur_i + 1, " ".join(_mur_o.split())[-300:]))
    print("[Runtime: use these results to take the next step instead of repeating the same code.]")
else:
    _mur_h20c["out"][_mur_key] = _mur_h20c["cur"] = []
'''.strip()

# 元の腕のコードは、この下に字下げして入れる (AppWorld は io、sys の import と exec を許さないので、
# 実行しない分岐は if で作り、出力は print を置き換えて取る)。最後まで来たら「例外なしで終わった」。
H20C_TAIL = '''
    _mur_o = "\\n".join(_mur_h20c["cur"])
    _mur_h20c["cur"] = None
    if _mur_o.strip():
        _mur_h20c["ok"].pop(_mur_key, None)
        _mur_h20c["ok"][_mur_key] = _mur_o
'''


def wrap(base_cls, name):
    class V(base_cls):
        def rewrite_code(self, code):
            src = base_cls.rewrite_code(self, code)
            body = "\n".join("    " + ln for ln in src.split("\n"))
            return "_MUR_CODE = %r\n" % code + H20C_HEAD + "\n" + body + "\n    pass" + H20C_TAIL
    V.name = name
    V.layer = getattr(base_cls, "layer", "") + " + OS (同じコードの塊の 3 回目は実行せず、前の出力と成果のまとめを返す、H20c)"
    V.about = getattr(base_cls, "about", "") + " に H20c を重ねる"
    return V
