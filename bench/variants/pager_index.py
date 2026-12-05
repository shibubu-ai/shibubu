"""X1 (SPEC 20.4): めくった一覧を OS が索引にし、モデルは条件の問いを書いて当たった行だけ読む (AppWorld)。

pager (W16 腕 1) と同じく、page_index を持つ道具を page_index なしで呼ぶと、ランタイムが最後までめくる。
この腕はさらに、その呼び出しに問いの引数を足せる:
  where={"欄": 値}                 欄 = 値 (文字は大小を区別しない。欄が一覧なら、値を含むか)
  where={"欄": {"contains": "x"}}  欄に含む (文字にして、大小を区別しない)
  where={"欄": {">": 3}}           比べる (">", "<", ">=", "<=", "!=")
  欄は "a.b" と書くと入れ子をたどる (途中が一覧なら、どれかが当たれば当たり)
  order="-欄" / order="欄"         並べる (- は大きい順)
  top=N                            先頭の N 件だけ
返るのは当たった行の一覧 (件数は len)。めくり切った一覧は OS が手元に持ち (索引)、同じ問いの呼び出しは
もう一度めくらずに引く。書き込み (show_ / search_ 以外の呼び出し) があったら手元の一覧は捨てる
(書き込みは全部 OS を通るので、古くなったかは OS が分かる)。

道具ごとの決め打ちはしない。用事の文面や値は使わない。問いの引数は AppWorld には渡さない。
指示文に 2 行足して、モデルにそのことを知らせる。where を使うかはモデルが決める (使わなければ pager と同じ)。
注意: 定義の確認 (api_docs.show_api_doc) と、めくるための呼び出しも API 呼び出しの数に入る (pager と同じ)。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape

INDEX = '''
try:
    _mur_index_ready
except NameError:
    _mur_index_ready = True
    _mur_real_apis = apis
    _mur_page_cache = {}
    _mur_rows = {}
    _mur_stats = {"queries": 0, "rows_all": 0, "rows_hit": 0, "cache_hits": 0}
    def _mur_has_page(app, name):
        key = (app, name)
        if key not in _mur_page_cache:
            try:
                doc = _mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name)
                _mur_page_cache[key] = any(p.get("name") == "page_index" for p in doc.get("parameters", []))
            except Exception:
                _mur_page_cache[key] = False
        return _mur_page_cache[key]
    def _mur_get(row, path):
        vals = [row]
        for part in str(path).split("."):
            nxt = []
            for v in vals:
                if isinstance(v, dict):
                    if part in v:
                        nxt.append(v[part])
                elif isinstance(v, list):
                    for x in v:
                        if isinstance(x, dict) and part in x:
                            nxt.append(x[part])
            vals = nxt
        return vals
    def _mur_norm(x):
        return x.strip().lower() if isinstance(x, str) else x
    def _mur_eq(v, want):
        if isinstance(v, list):
            return any(_mur_eq(x, want) for x in v)
        return _mur_norm(v) == _mur_norm(want)
    def _mur_test(v, cond):
        if isinstance(cond, dict):
            for op, want in cond.items():
                if op == "contains":
                    if not (str(want).lower() in str(v).lower()):
                        return False
                elif op in ("==", "="):
                    if not _mur_eq(v, want):
                        return False
                elif op == "!=":
                    if _mur_eq(v, want):
                        return False
                elif op in (">", "<", ">=", "<="):
                    try:
                        ok = {">": v > want, "<": v < want, ">=": v >= want, "<=": v <= want}[op]
                    except TypeError:
                        return False
                    if not ok:
                        return False
                else:
                    raise ValueError("where: unknown operator %r (use contains, ==, !=, >, <, >=, <=)" % op)
            return True
        return _mur_eq(v, cond)
    def _mur_match(row, where):
        for path, cond in where.items():
            vals = _mur_get(row, path)
            if not any(_mur_test(v, cond) for v in vals):
                return False
        return True
    def _mur_query(rows, where, order, top):
        if where is not None and not isinstance(where, dict):
            raise ValueError("where must be a dict like {'field': value}")
        out = [r for r in rows if _mur_match(r, where)] if where else list(rows)
        if order:
            desc = str(order).startswith("-")
            key = str(order).lstrip("-+")
            def first(r):
                vs = _mur_get(r, key)
                return vs[0] if vs else None
            has = [r for r in out if first(r) is not None]
            none = [r for r in out if first(r) is None]
            try:
                has.sort(key=first, reverse=desc)
            except TypeError:
                has.sort(key=lambda r: str(first(r)), reverse=desc)
            out = has + none
        if top is not None:
            out = out[:int(top)]
        _mur_stats["queries"] += 1
        _mur_stats["rows_all"] += len(rows)
        _mur_stats["rows_hit"] += len(out)
        return out
    class _MurApp:
        def __init__(self, app):
            self._app = app
            self._real = getattr(_mur_real_apis, app)
        def __getattr__(self, name):
            f = getattr(self._real, name)
            app = self._app
            def call(*a, **k):
                where = k.pop("where", None)
                order = k.pop("order", None)
                top = k.pop("top", None)
                if not (name.startswith("show_") or name.startswith("search_")):
                    _mur_rows.clear()
                if "page_index" in k or not _mur_has_page(app, name):
                    if where is not None or order is not None or top is not None:
                        raise TypeError("where/order/top work only on APIs that have page_index, called without page_index")
                    return f(*a, **k)
                key = (app, name, repr(a), repr(sorted(k.items())))
                if key in _mur_rows:
                    _mur_stats["cache_hits"] += 1
                    out = _mur_rows[key]
                else:
                    out, i = [], 0
                    while i < 200:
                        r = f(*a, page_index=i, **k)
                        if not isinstance(r, list):
                            if i == 0:
                                return r
                            break
                        if not r:
                            break
                        out += r
                        i += 1
                    _mur_rows[key] = out
                if where is None and order is None and top is None:
                    return list(out)
                return _mur_query(out, where, order, top)
            return call
    class _MurApis:
        def __getattr__(self, app):
            if app in ("api_docs", "supervisor"):
                return getattr(_mur_real_apis, app)
            return _MurApp(app)
    apis = _MurApis()
'''.strip()

NOTE = ("\n\nNote from the runtime: for any API that has a page_index parameter, if you omit page_index, "
        "the call returns all pages joined into one list. "
        "On such a call you can also ask the runtime to filter the list for you instead of reading it all: "
        "where={\"field\": value} keeps items whose field equals value (strings ignore case), "
        "where={\"field\": {\"contains\": \"text\"}} keeps items whose field contains the text, "
        "where={\"field\": {\">=\": x}} compares (also \">\", \"<\", \"<=\", \"!=\"), and \"a.b\" reaches a nested field. "
        "order=\"-field\" sorts largest first (order=\"field\" smallest first), and top=N keeps the first N items. "
        "It returns only the matching items, so you read less.")


class Variant(Shape):
    name = "pager_index"
    layer = "言語 (一覧をめくり切る) + OS (めくった一覧を索引にし、条件の問いで当たった行だけ返す)"
    about = "AppWorld で pager に加え、page_index なしの呼び出しに where/order/top を足すと OS が当たった行だけ返す (X1)"

    def rewrite_code(self, code):
        return INDEX + "\n" + code

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages
