"""pager_h23 に「まとめ書きの確かめ」を重ねる (spec 2 の指定、2026-12-01、腕 pager_h23_bulk)。

同じ書き込みの API (api_doc の method が GET 以外。auth/login は除く) を 1 つの用事で 4 回目に呼ぼうとしたら、
ランタイムが 4 回目を実行せずに 1 度だけ止め、(1) 既に実行した 3 回の引数と、(2) 直前に読んだ一覧 (辞書の並び) の
id と絞りに使える欄 (文字・数・真偽の欄) を表にして見せ、「依頼の条件に合う物だけを選び直す」往復を 1 回はさむ。
巻き戻しではなく確かめの一手。2 回目以降は止めない。用事の文面や値は使わない (表はモデルが既に読んだ結果だけ)。
2 組目の絞り込み漏れ 5 件の数え (inbox-spec/implementer4.md 2026-12-01 12:50Z) で、絞る欄は 5 件とも既に読んだ結果にあった。
この門が届くのは同じ書き込みを多く呼ぶ型 (ccb4494 系) だけで、1 通の文に並べる型 (29caf6f 系) には出ない。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23, PAGER, ACTION_PRELUDE

MARK = "Runtime check (once per task)"
BULK_PRELUDE = '''
try:
    _mur_bulk_ready
except NameError:
    _mur_bulk_ready = True
    _mur_bulk = {"n": {}, "done": {}, "fired": False, "last": None}
    _mur_wcache = {}
    def _mur_is_write(app, name):
        key = (app, name)
        if key not in _mur_wcache:
            try:
                m = str(_mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name).get("method", "GET")).upper()
            except Exception:
                m = "GET"
            _mur_wcache[key] = m != "GET" and "login" not in name and "logout" not in name
        return _mur_wcache[key]
    def _mur_cell(v):
        s = str(v).replace("\\n", " ").replace("|", "/")
        return s if len(s) <= 40 else s[:37] + "..."
    def _mur_table(rows):
        rows = [r for r in rows if isinstance(r, dict)][:40]
        if not rows:
            return "(none)"
        keys = [k for k in rows[0] if all(isinstance(r.get(k), (str, int, float, bool)) or r.get(k) is None for r in rows)][:8]
        out = ["| " + " | ".join(keys) + " |", "|" + "---|" * len(keys)]
        out += ["| " + " | ".join(_mur_cell(r.get(k)) for k in keys) + " |" for r in rows]
        return "\\n".join(out)
    _mur_bulk_inner = _MurApp.__getattr__
    def _mur_bulk_getattr(self, name):
        f = _mur_bulk_inner(self, name)
        app = self._app
        def call(*a, **k):
            if _mur_is_write(app, name):
                key = (app, name)
                n = _mur_bulk["n"].get(key, 0)
                if n >= 3 and not _mur_bulk["fired"]:
                    _mur_bulk["fired"] = True
                    done = "\\n".join("  - " + ", ".join("%s=%s" % (kk, _mur_cell(vv)) for kk, vv in d.items()) for d in _mur_bulk["done"][key])
                    last = _mur_bulk["last"]
                    tab = ("The last list you read (%s.%s, %d items):\\n%s" % (last[0], last[1], len(last[2]), _mur_table(last[2]))) if last else "No list has been read yet."
                    raise Exception(
                        "%s: this code was about to call %s.%s a 4th time. That 4th call was NOT executed.\\n"
                        "Already executed (%d calls):\\n%s\\n%s\\n"
                        "Before writing more, re-read the task and decide which of these items actually satisfy the task's condition. "
                        "Then write code that calls %s.%s only for the matching items that are not already done."
                        % ("''' + MARK + '''", app, name, n, done, tab, app, name))
                r = f(*a, **k)
                _mur_bulk["n"][key] = n + 1
                _mur_bulk["done"].setdefault(key, []).append({kk: vv for kk, vv in k.items() if kk not in ("access_token", "password")})
                return r
            r = f(*a, **k)
            if isinstance(r, list) and r and isinstance(r[0], dict):
                _mur_bulk["last"] = (app, name, r)
            return r
        return call
    _MurApp.__getattr__ = _mur_bulk_getattr
'''.strip()


class Variant(H23):
    name = "pager_h23_bulk"
    layer = H23.layer + " + OS (同じ書き込みの 4 回目の前に 1 度だけ確かめの往復)"
    about = "pager_h23 に、同じ書き込みの API の 4 回目を 1 度だけ止めて、対象の表を見せて選び直させる門を重ねる"

    def rewrite_code(self, code):
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind == "action" else "") + "\n" + BULK_PRELUDE
        return pre + "\n" + code
