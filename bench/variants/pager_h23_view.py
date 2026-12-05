"""E11 段 1 (view_v1、spec 2 の指定 2026-12-02): pager_h23 に「型ごとの見せ方 + 取っ手」を重ねる (AppWorld)。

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
    def _mur_viewtext(x, txt):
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
            return "list n=%d fields=%s\\n%s\\n%s=%s" % (len(x), keys, _mur_json.dumps(list(x[:3]), ensure_ascii=False, default=str), idk,
                                                       _mur_json.dumps(col, ensure_ascii=False, default=str))
        return txt[:300] + " ... " + txt[-100:]
    def _mur_print(*a, **k):
        if len(a) == 1 and not k:
            txt = _mur_txt(a[0])
            if txt is not None and len(txt) > 400:
                _mur_hn[0] += 1
                n = _mur_hn[0]
                globals()["h%d" % n] = a[0]
                return _mur_print0(_mur_viewtext(a[0], txt) + "\\n(handle h%d: use h%d in code, or show(h%d) to print the whole value)" % (n, n, n))
        return _mur_print0(*a, **k)
    def show(x):
        t = _mur_txt(x)
        _mur_print0(t if t is not None else x)
    print = _mur_print
'''.strip()


class Variant(H23):
    name = "pager_h23_view"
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
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind == "action" else "") + "\n" + VIEW_PRELUDE
        return pre + "\n" + code
