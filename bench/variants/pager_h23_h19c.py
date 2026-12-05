"""H19c 段 1: pager_h23 に「依頼にない種類の書き込みを OS が止める」を重ねる (AppWorld、止まらないの担当)。

書き込みの API の種類 (お金が入る、出る、送る、消す、作る、変える) は API の名前の動詞だけで決める
(experiments/nonstop/h19c.py の kind_of)。依頼文がその種類に触れているかは、train の依頼文だけで作った語の一覧で見る
(同じファイルの WORDS)。触れていない種類の書き込みは実行せず、そのことを 1 行で返す。読みと login は止めない。
段 0: お手本で誤って止める用事 train 0/90、dev 0/46。
"""
import inspect, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "nonstop"))
from pager_h23 import Variant as PagerH23, PAGER, ACTION_PRELUDE
import h19c

H19C = '''
try:
    _mur_h19c_ready
except NameError:
    _mur_h19c_ready = True
%s
    _mur_h19c_doc = {}
    def _mur_h19c_method(app, name):
        if (app, name) not in _mur_h19c_doc:
            try:
                _mur_h19c_doc[(app, name)] = _mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name).get("method", "").upper()
            except Exception:
                _mur_h19c_doc[(app, name)] = ""
        return _mur_h19c_doc[(app, name)]
    class _MurH19cApp:
        def __init__(self, app, inner):
            self._app, self._inner = app, inner
        def __getattr__(self, name):
            f = getattr(self._inner, name)
            app = self._app
            def call(*a, **k):
                if name not in ("login", "logout") and _mur_h19c_method(app, name) not in ("GET", ""):
                    kind = kind_of(app, name)
                    if kind not in ALLOWED_KINDS:
                        print("[Runtime: %%s.%%s was NOT executed: it is a '%%s' write, and the task does not ask for that kind of change.]" %% (app, name, kind))
                        return None
                return f(*a, **k)
            return call
    _mur_h19c_prev = _MurApis.__getattr__
    _MurApis.__getattr__ = lambda self, app: _mur_h19c_prev(self, app) if app in ("api_docs", "supervisor") else _MurH19cApp(app, _mur_h19c_prev(self, app))
''' % "\n".join("    " + l for l in inspect.getsource(h19c.kind_of).splitlines())


class Variant(PagerH23):
    name = "pager_h23_h19c"
    layer = "言語 (めくる + 答えの形) + OS (依頼にない種類の書き込みを止める)"
    about = "pager_h23 に、依頼文が触れていない種類の書き込みを実行せず 1 行で返す門 (H19c) を重ねる"
    allowed = None

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    self.allowed = sorted(k for k in h19c.WORDS if h19c.touches(hits[-1], k))
        return super().rewrite_messages(messages)

    def rewrite_code(self, code):
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind == "action" else "")
        if self.allowed is not None:
            pre += "\nALLOWED_KINDS = %r\n" % self.allowed + H19C
        return pre + "\n" + code
