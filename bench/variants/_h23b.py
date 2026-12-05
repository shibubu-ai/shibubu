"""H23b (SPEC 12.15、止まらないの担当): 答えの形を呼び出しの記録で見る門を、pager に重ねる。

ランタイムの前置きが、呼び出しを記録する (読みの戻り値の原子と、状態を変える呼び出しがあったか)。
complete_task(answer=...) が来たとき、状態を変える呼び出しが 1 回以上あり、答えが読んだどの値にも無ければ:
  back   1 回だけ実行せずに事実を返す (2 回目は通す)
  clear  答えを外して実行する (OS が答えを空に直して通す)
道具の種類 (読むだけか、状態を変えるか) は道具の定義の method だけで決める。用事の文面は使わない。
"""
from pager import PAGER, NOTE, Variant as Pager

H23B = '''
try:
    _mur_h23b_ready
except NameError:
    _mur_h23b_ready = True
    _mur_h23b = {"wrote": False, "seen": set(), "gated": False}
    _mur_method_cache = {}
    def _mur_method(app, name):
        key = (app, name)
        if key not in _mur_method_cache:
            try:
                _mur_method_cache[key] = _mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name).get("method", "").upper()
            except Exception:
                _mur_method_cache[key] = ""
        return _mur_method_cache[key]
    def _mur_atoms(v):
        if isinstance(v, dict):
            for x in v.values():
                _mur_atoms(x)
        elif isinstance(v, (list, tuple)):
            for x in v:
                _mur_atoms(x)
        elif isinstance(v, bool) or v is None:
            pass
        else:
            _mur_h23b["seen"].add(str(v).strip().lower())
    _MurPagerApp = _MurApp
    class _MurApp(_MurPagerApp):
        def __getattr__(self, name):
            f = _MurPagerApp.__getattr__(self, name)
            app = self._app
            def call(*a, **k):
                if _mur_method(app, name) == "GET":
                    r = _mur_repeat(app, name, a, k, f)
                else:
                    r = f(*a, **k)
                if name != "login" and _mur_method(app, name) not in ("GET", ""):
                    _mur_h23b["wrote"] = True
                _mur_atoms(r)
                return r
            return call
    class _MurSupervisor:
        def __getattr__(self, name):
            f = getattr(_mur_real_apis.supervisor, name)
            if name != "complete_task":
                def call(*a, **k):
                    r = f(*a, **k)
                    _mur_atoms(r)
                    return r
                return call
            def done(*a, **k):
                ans = k.get("answer")
                if _mur_h23b["wrote"] and ans not in (None, "") and str(ans).strip().lower() not in _mur_h23b["seen"]:
                    if MODE == "clear":
                        k.pop("answer", None)
                        print("[Runtime: this task changed app state and the answer did not come from any data read, so the OS removed the answer.]")
                    elif not _mur_h23b["gated"]:
                        _mur_h23b["gated"] = True
                        print("[Runtime: complete_task was NOT executed. This task changed app state, and the answer you pass (%r) "
                              "does not appear in any data you read. If the task does not ask a question, call "
                              "apis.supervisor.complete_task() without an answer.]" % (ans,))
                        return None
                return f(*a, **k)
            return done
    _mur_rep = {}
    def _mur_repeat(app, name, a, k, f):
        """H20b: 同じ引数の同じ呼び出しが 3 回目に来たら実行せず、前の結果を一言つきで返す。"""
        if not REPEAT:
            return f(*a, **k)
        try:
            key = (app, name, repr(a), repr(sorted(k.items())))
        except Exception:
            return f(*a, **k)
        n, last = _mur_rep.get(key, (0, None))
        if n >= 2:
            _mur_rep[key] = (n + 1, last)
            print("[Runtime: %s.%s was called with the same arguments %d times. It was not run again; this is the same "
                  "result as before. You have already read it.]" % (app, name, n + 1))
            return last
        r = f(*a, **k)
        _mur_rep[key] = (n + 1, r)
        return r
    class _MurDocs:
        def __getattr__(self, name):
            f = getattr(_mur_real_apis.api_docs, name)
            return lambda *a, **k: _mur_repeat("api_docs", name, a, k, f)
    class _MurApis2(_MurApis):
        def __getattr__(self, app):
            if app == "supervisor":
                return _MurSupervisor()
            if app == "api_docs":
                return _MurDocs()
            return _MurApp(app)
    apis = _MurApis2()
'''.strip()


class Base(Pager):
    mode = "back"
    repeat = False

    def rewrite_code(self, code):
        return PAGER + "\nMODE = %r\nREPEAT = %r\n" % (self.mode, self.repeat) + H23B + "\n" + code
