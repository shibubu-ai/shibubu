"""E11 段 1 (view_v3、2026-12-02、view_v2b の暴走 (cf6abd2_3、50 往復) の方法の穴を直した版)。
v2b からの変更は 2 つだけ: (1) 取っ手に入れた値 (同じ文字列) を print したら、見せ方に回さず上限 6000 字まで全文を出し、新しい取っ手を作らない
(show も同じ上限)。(2) 同じコードの数えで、取っ手の番号 (h12 など) を hN にそろえて数える (番号違いのくり返しも 3 回目で止める)。
以下は v2b の説明。
"""
"""E11 段 1 (view_v3、spec 2 (v2 の show が値を返さなかった穴を直した版: show は全文を print して値も返す) の指定 2026-12-02。v1 からの変更: api_docs は切らない、切った所に続きの書き方を具体的に 1 行、同じコードの 3 回目は実行せず止める)。
元の説明 (view_v1): pager_h23 に「型ごとの見せ方 + 取っ手」を重ねる (AppWorld)。

モデルが print した大きい値 (JSON にして 400 字を超えるもの) は、全文の代わりに短い見せ方 (view_v1) を出し、
生の値を h1、h2、… の名前の取っ手でコードの側に持つ。コードは h3[0]['id'] のように直接参照でき、show(h3) で全文を出せる。
見せ方: api_docs の応答は app.api(引数名:型*必須=既定 制約)・method・応答の形、リストは件数・欄名・先頭 3 件+全件(60 まで)の id/名前の欄、
それ以外 (長い文字列・辞書) は先頭 300 字+末尾 100 字。エラー (Traceback) は print を通らないので全文のまま。
用事の文面や値は使わない。指示文に 1 段落足して取っ手と show をモデルに知らせる。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23, PAGER, ACTION_PRELUDE

VIEW_NOTE = ("\n\nNote from the runtime: when you print a large value (more than 400 characters), only a short view is shown and the value is "
             "kept under a handle name such as h3. You can use the handle directly in code (for example h3[0]['id'] or [x for x in h3 if ...]) "
             "and call show(h3) to print the whole value.")

VIEW_PRELUDE = '''
try:
    _mur_view_ready
except NameError:
    _mur_view_ready = True
    import json as _mur_json
    import builtins as _mur_b
    _mur_hn = [0]
    _mur_handled = set()
    _mur_CAP = 6000
    def _mur_full(t):
        if len(t) > _mur_CAP:
            return t[:_mur_CAP] + "\\n... (cut at %d of %d characters; use slices such as h3[a:b])" % (_mur_CAP, len(t))
        return t
    _mur_print0 = _mur_b.print
    def _mur_txt(x):
        if isinstance(x, (list, dict, tuple)):
            try:
                return _mur_json.dumps(x, ensure_ascii=False, default=str)
            except Exception:
                return None
        if isinstance(x, str):
            return x
        return None
    def _mur_viewtext(x, txt, n):
        if isinstance(x, dict) and "parameters" in x and "api_name" in x:
            ps = []
            for p in x.get("parameters", []):
                if isinstance(p, dict):
                    t = "%s:%s%s" % (p.get("name"), p.get("type"), "*" if p.get("required") else "")
                    if p.get("default") is not None:
                        t += "=%s" % p.get("default")
                    if p.get("constraints"):
                        t += " %s" % _mur_json.dumps(p.get("constraints"), ensure_ascii=False)
                    ps.append(t)
            return "%s.%s(%s) %s %s" % (x.get("app_name", ""), x.get("api_name", ""), ", ".join(ps), x.get("method", ""),
                                        _mur_json.dumps(x.get("response_schemas", {}).get("success", ""), ensure_ascii=False)[:200])
        if isinstance(x, (list, tuple)) and x and all(isinstance(d, dict) for d in x):
            keys = sorted({k for d in x[:50] for k in d})
            idk = [k for k in keys if k == "id" or k.endswith("_id") or k in ("name", "title")][:2]
            col = [[d.get(k) for k in idk] for d in x[:60]]
            return "list n=%d fields=%s\\n%s\\n%s=%s\\n(rest: h%d[3:] or show(h%d))" % (len(x), keys, _mur_json.dumps(list(x[:3]), ensure_ascii=False, default=str), idk,
                                                       _mur_json.dumps(col, ensure_ascii=False, default=str), n, n)
        return txt[:300] + " ... " + txt[-100:] + "\\n(rest: h%d[300:-100] or show(h%d))" % (n, n)
    def _mur_print(*a, **k):
        if len(a) == 1 and not k:
            txt = _mur_txt(a[0])
            if isinstance(a[0], dict) and "parameters" in a[0] and "api_name" in a[0]:
                return _mur_print0(*a, **k)
            if txt is not None and len(txt) > 400 and txt in _mur_handled:
                return _mur_print0(_mur_full(txt))
            if txt is not None and len(txt) > 400:
                _mur_handled.add(txt)
                _mur_hn[0] += 1
                n = _mur_hn[0]
                globals()["h%d" % n] = a[0]
                return _mur_print0(_mur_viewtext(a[0], txt, n) + "\\n(handle h%d: use h%d in code, or show(h%d) to print the whole value)" % (n, n, n))
        return _mur_print0(*a, **k)
    def show(x):
        t = _mur_txt(x)
        _mur_print0(_mur_full(t) if t is not None else x)
        return x
    print = _mur_print
    _mur_seen = {}
    def _mur_chk(code_id):
        _mur_seen[code_id] = _mur_seen.get(code_id, 0) + 1
        if _mur_seen[code_id] >= 3:
            raise Exception("Runtime check: this exact code was already run %d times and was NOT run again. Its output was the same. Use show(hN) with the handle of a value you printed to see the whole value, or try a different approach." % (_mur_seen[code_id] - 1))
'''.strip()


class Variant(H23):
    name = "pager_h23_view3"
    layer = H23.layer + " + 型ごとの見せ方と取っ手 (view_v1)"
    about = "pager_h23 に、大きい print を短い見せ方に替え、生の値を取っ手 h1.. で持つ (E11 段 1)"

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if VIEW_NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + VIEW_NOTE + "\n\n"
                break
        return messages

    def rewrite_code(self, code):
        import hashlib, re
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind == "action" else "") + "\n" + VIEW_PRELUDE
        cid = hashlib.md5(re.sub(r"\bh\d+\b", "hN", code.strip()).encode()).hexdigest()[:12]
        return pre + "\n_mur_chk(%r)\n" % cid + code
