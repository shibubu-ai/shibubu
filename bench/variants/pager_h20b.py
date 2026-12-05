"""pager + H20b (SPEC 13 章、KV 2b が書いた。spec 2 の決め 2026-12-01 04:58Z): くり返しを切る。

同じ道具・同じ引数の呼び出しが 3 回目に来たら、OS は実行せず、1 回目の結果を一言つきで返す。2 回目までは普通に実行する。
読み出しにも書き込みにも当てる (api_docs と、supervisor の complete_task 以外を含む)。止め切らない (例外にしない)。
鍵と返す文は学習の担当 (implementer 4、bench/mcpmark_run.py) と同じ: 道具の名前 + 引数を sort_keys した JSON。
読みだけに当てる形は止まらないの担当の pager_h23b_h20b (H23b の門つき)。こちらは H23b を重ねず、pager との差だけを見る。
同じ切り替えを言語の芯にも入れた (lang/core.py の features "h20b")。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import PAGER, Variant as Pager

H20B = '''
try:
    _mur_h20b_ready
except NameError:
    _mur_h20b_ready = True
    import json as _mur_json
    _mur_h20b = {}
    _mur_h20b_hits = [0]
    def _mur_h20b_call(tool, f, a, k):
        try:
            key = tool + _mur_json.dumps({"args": list(a), "kwargs": k}, sort_keys=True, default=str)
        except Exception:
            return f(*a, **k)
        n, first = _mur_h20b.get(key, (0, None))
        if n >= 2:
            _mur_h20b[key] = (n + 1, first)
            _mur_h20b_hits[0] += 1
            print("Note from the system: this exact call (same tool, same arguments) was already made %d times; "
                  "it was not run again. Result of the first call:\\n%s" % (n, first))
            return first
        r = f(*a, **k)
        _mur_h20b[key] = (n + 1, r if n == 0 else first)
        return r
    class _MurH20bApp:
        def __init__(self, app, inner):
            self._app, self._inner = app, inner
        def __getattr__(self, name):
            f = getattr(self._inner, name)
            if self._app == "supervisor" and name == "complete_task":
                return f
            return lambda *a, **k: _mur_h20b_call(self._app + "." + name, f, a, k)
    _MurPagerApis = _MurApis
    class _MurApis(_MurPagerApis):
        def __getattr__(self, app):
            return _MurH20bApp(app, _MurPagerApis.__getattr__(self, app))
    apis = _MurApis()
'''.strip()


class Variant(Pager):
    name = "pager_h20b"
    layer = "言語 (めくる) + OS (同じ呼び出しの 3 回目を切る)"
    about = "pager に、同じ道具・同じ引数の 3 回目は実行せず 1 回目の結果を一言つきで返す形 (H20b、読みも書き込みも) を重ねる"

    def rewrite_code(self, code):
        return PAGER + "\n" + H20B + "\n" + code
