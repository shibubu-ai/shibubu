"""H17 の形の門 (SPEC 12.15 F1、14 章の H11): 一部の値が書き込みか答えに使われたまま終わりを申告したら、1 回だけ申告を通さず事実を返す。

「一部の値」は、ページのある一覧で、満杯のページ (件数 = page_limit) のまま先を読まなかった呼び出しの戻り値。
「使われた」は、その戻り値の中の文字列か数が、成功した状態を変える呼び出しの引数か、complete_task の答えに出ること
(experiments/nonstop/h12_15.py の analyze と同じ取り方、資格の受け渡しは数えない)。返す事実は h11_gate.gate の
「満杯のページ」の文と同じ。experiments/nonstop/ の門は実行の外で記録を見るが、ここは shape と同じ代理なので、
モデルのコードの前に apis を包む前置きを付け、呼び出しの記録と門を Python の中で持つ。API は足さない
(定義を見る api_docs.show_api_doc だけは、pager と同じく呼び出しの数に入る)。道具ごとの決め打ちはしない。

pager と重ねるときは parts = ["pager", "h17gate"] (門の前置きが先に走り、本物の apis を包む。pager はその外を包む)。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape

GATE = '''
try:
    _mur_gate_ready
except NameError:
    _mur_gate_ready = True
    _mur_gate_apis = apis
    _mur_gate_calls = []
    _mur_gate_used = [False]
    _mur_gate_docs = {}
    def _mur_gate_doc(app, name):
        if (app, name) not in _mur_gate_docs:
            try:
                _mur_gate_docs[(app, name)] = _mur_gate_apis.api_docs.show_api_doc(app_name=app, api_name=name)
            except Exception:
                _mur_gate_docs[(app, name)] = None
        return _mur_gate_docs[(app, name)]
    def _mur_atoms(v, out):
        if isinstance(v, dict):
            for x in v.values():
                _mur_atoms(x, out)
        elif isinstance(v, (list, tuple)):
            for x in v:
                _mur_atoms(x, out)
        elif isinstance(v, bool) or v is None:
            pass
        elif isinstance(v, (int, float)):
            out.add(str(v))
        else:
            s = str(v).strip().lower()
            if s:
                out.add(s)
        return out
    def _mur_gate_facts(answer):
        used = set()
        for c in _mur_gate_calls:
            if c["method"] != "GET" and c["ok"] and not c["cred"]:
                _mur_atoms(c["data"], used)
        if answer not in (None, ""):
            _mur_atoms(answer, used)
        groups = {}
        for c in _mur_gate_calls:
            if c["paged"] and c["ok"]:
                key = (c["app"], c["api"], repr(sorted((k, repr(v)) for k, v in c["data"].items() if k != "page_index")))
                if key not in groups or c["data"].get("page_index", 0) >= groups[key]["data"].get("page_index", 0):
                    groups[key] = c
        facts, partial = [], set()
        for key, last in groups.items():
            if last["n"] is not None and last["limit"] and last["n"] >= last["limit"]:
                for c in _mur_gate_calls:
                    if c["paged"] and c["ok"] and (c["app"], c["api"]) == key[:2]:
                        _mur_atoms(c["full"], partial)
                facts.append("apis.%s.%s returned a full page (%d items, page_limit %s) at page_index=%d, and later pages "
                             "were not read." % (last["app"], last["api"], last["n"], last["limit"], last["data"].get("page_index", 0)))
        partial = {s for s in partial if len(s) >= 2}
        return facts if partial & used else []
    class _MurGateApp:
        def __init__(self, app):
            self._app = app
            self._real = getattr(_mur_gate_apis, app)
        def __getattr__(self, name):
            f = getattr(self._real, name)
            app = self._app
            def call(*a, **k):
                d = _mur_gate_doc(app, name) or {}
                ps = d.get("parameters") or []
                if app == "supervisor" and name == "complete_task" and not _mur_gate_used[0]:
                    facts = _mur_gate_facts(k.get("answer", a[0] if a else None))
                    if facts:
                        _mur_gate_used[0] = True
                        print("complete_task was NOT executed, because the OS found facts to check first:\\n" +
                              "\\n".join("- " + x for x in facts) + "\\nIf the task is still done given these facts, call complete_task again.")
                        return None
                c = dict(app=app, api=name, method=str(d.get("method", "?")).upper(),
                         data={x: y for x, y in k.items() if x != "access_token"},
                         paged=any(p.get("name") == "page_index" for p in ps),
                         limit=k.get("page_limit", next((p.get("default") for p in ps if p.get("name") == "page_limit"), None)),
                         cred=any(p.get("name") == "password" for p in ps), ok=False, n=None, full=None)
                _mur_gate_calls.append(c)
                r = f(*a, **k)
                c.update(ok=True, n=len(r) if isinstance(r, list) else None, full=r)
                return r
            return call
    class _MurGateApis:
        def __getattr__(self, app):
            if app == "api_docs":
                return getattr(_mur_gate_apis, app)
            return _MurGateApp(app)
    apis = _MurGateApis()
'''.strip()


class Variant(Shape):
    name = "h17gate"
    layer = "OS (終わりの申告の門、H17 の形)"
    about = "満杯のページのまま先を読まなかった一覧の値が、書き込みか答えに使われたまま終わりを申告したら、1 回だけ通さず事実を返す (H17)"

    def rewrite_code(self, code):
        return GATE + "\n" + code
