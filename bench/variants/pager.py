"""W16 腕 1: 一覧を最後まで取るのは言語がやる (AppWorld)。

AppWorld の調整用で 4B が落とした用事の多くは、一覧の道具を 1〜2 ページしか呼ばず、最後までめくっていなかった。
「ページをめくる」手順は、用事を終えるために要るが、モデルが毎回書く必要はない。
道具の定義に page_index の引数があるかだけを機械的に見て (道具ごとの決め打ちはしない)、
モデルが page_index を指定せずに呼んだら、ランタイムが空のページが返るまでめくって、つないだ一覧を返す。
指示文に 1 行だけ足して、モデルにそのことを知らせる。

仕組みは shape と同じ代理: モデルが書いたコードの前に、apis を包む前置きを付けてから実行に回す。
会話の履歴には、モデルが書いたままのコードを戻す。用事の文面や値は使わない。
注意: 定義の確認 (api_docs.show_api_doc) と、めくるための呼び出しも API 呼び出しの数に入る。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape

PAGER = '''
try:
    _mur_pager_ready
except NameError:
    _mur_pager_ready = True
    _mur_real_apis = apis
    _mur_page_cache = {}
    def _mur_has_page(app, name):
        key = (app, name)
        if key not in _mur_page_cache:
            try:
                doc = _mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name)
                _mur_page_cache[key] = any(p.get("name") == "page_index" for p in doc.get("parameters", []))
            except Exception:
                _mur_page_cache[key] = False
        return _mur_page_cache[key]
    class _MurApp:
        def __init__(self, app):
            self._app = app
            self._real = getattr(_mur_real_apis, app)
        def __getattr__(self, name):
            f = getattr(self._real, name)
            app = self._app
            def call(*a, **k):
                if "page_index" in k or not _mur_has_page(app, name):
                    return f(*a, **k)
                out, i = [], 0
                while i < 200:
                    r = f(*a, page_index=i, **k)
                    if not isinstance(r, list):
                        return r if i == 0 else out
                    if not r:
                        break
                    out += r
                    i += 1
                return out
            return call
    class _MurApis:
        def __getattr__(self, app):
            if app in ("api_docs", "supervisor"):
                return getattr(_mur_real_apis, app)
            return _MurApp(app)
    apis = _MurApis()
'''.strip()

NOTE = ("\n\nNote from the runtime: for any API that has a page_index parameter, if you omit page_index, "
        "the call returns all pages joined into one list.")


class Variant(Shape):
    name = "pager"
    layer = "言語 (一覧を最後までめくる)"
    about = "AppWorld で、page_index を持つ道具を page_index なしで呼ぶと、ランタイムが最後までめくってつないだ一覧を返す (W16 腕 1)"

    def rewrite_code(self, code):
        return PAGER + "\n" + code

    def rewrite_messages(self, messages):
        # 最初の利用者の発言 (指示文と用事) の後ろに 1 行足す
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages
