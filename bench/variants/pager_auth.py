"""pager + 認証を OS が持つ (spec 2 の決め、2026-12-01 09:56Z、runner 2 が書いた)。

根拠 (spec 2): お手本のコードのトークンの 13.9% が認証。4B の誤りの後始末 28 回のうち、認証と変数名の取り違えで 32% (approach)。
仕組み (道具ごとの決め打ちはしない。定義だけを機械的に見る):
- 道具の定義に access_token の引数があれば、OS がその値を差し込む。モデルが書いた値は OS の値で上書きする。
- 値は、そのアプリで初めて要ったときに OS がログインして作る (supervisor の profile と account_passwords を読み、
  apis.<app>.login(username=..., password=...))。username は profile の email、phone のアプリだけ phone_number
  (AppWorld の決まり)。ログインに失敗したら差し込まず、モデルの書いた値のまま呼ぶ。
- api_docs.show_api_doc の答えから access_token の欄を消す。指示文に 1 行足して知らせる。
- モデルが自分で login を呼ぶのは止めない。
注意: OS のログインと、そのための supervisor の読み出しも API 呼び出しの数に入る。
AppWorld の決まり 3 (道具の側で API を呼ばない) から外れるのは、この腕の中身そのもの (spec の決め) なので、腕の札で分けて読む。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import PAGER, NOTE as PAGER_NOTE, Variant as Pager

AUTH = '''
try:
    _mur_auth_ready
except NameError:
    _mur_auth_ready = True
    _mur_auth_tok = {}
    _mur_auth_need = {}
    _mur_auth_who = {}
    _mur_auth_stats = {"login_ok": 0, "login_fail": 0, "injected": 0, "overwrote": 0}
    def _mur_auth_needs(app, name):
        key = (app, name)
        if key not in _mur_auth_need:
            try:
                doc = _mur_real_apis.api_docs.show_api_doc(app_name=app, api_name=name)
                _mur_auth_need[key] = any(p.get("name") == "access_token" for p in doc.get("parameters", []))
            except Exception:
                _mur_auth_need[key] = False
        return _mur_auth_need[key]
    def _mur_auth_token(app):
        if app in _mur_auth_tok:
            return _mur_auth_tok[app]
        tok = None
        try:
            if not _mur_auth_who:
                prof = _mur_real_apis.supervisor.show_profile()
                _mur_auth_who["email"] = prof.get("email")
                _mur_auth_who["phone"] = prof.get("phone_number")
                _mur_auth_who["pw"] = {p.get("account_name"): p.get("password") for p in _mur_real_apis.supervisor.show_account_passwords()}
            user = _mur_auth_who["phone"] if app == "phone" else _mur_auth_who["email"]
            pw = _mur_auth_who["pw"].get(app)
            if user and pw:
                tok = getattr(_mur_real_apis, app).login(username=user, password=pw).get("access_token")
        except Exception:
            tok = None
        _mur_auth_stats["login_ok" if tok else "login_fail"] += 1
        _mur_auth_tok[app] = tok
        return tok
    class _MurAuthApp:
        def __init__(self, app, inner):
            self._app, self._inner = app, inner
        def __getattr__(self, name):
            f = getattr(self._inner, name)
            app = self._app
            if not _mur_auth_needs(app, name):
                return f
            def call(*a, **k):
                tok = _mur_auth_token(app)
                if tok:
                    _mur_auth_stats["overwrote" if "access_token" in k else "injected"] += 1
                    k["access_token"] = tok
                return f(*a, **k)
            return call
    class _MurAuthDocs:
        def __getattr__(self, name):
            f = getattr(_mur_real_apis.api_docs, name)
            if name != "show_api_doc":
                return f
            def call(*a, **k):
                r = f(*a, **k)
                if isinstance(r, dict) and isinstance(r.get("parameters"), list):
                    r = dict(r, parameters=[p for p in r["parameters"] if p.get("name") != "access_token"])
                return r
            return call
    _MurPagerApis2 = _MurApis
    class _MurApis(_MurPagerApis2):
        def __getattr__(self, app):
            if app == "api_docs":
                return _MurAuthDocs()
            inner = _MurPagerApis2.__getattr__(self, app)
            if app == "supervisor":
                return inner
            return _MurAuthApp(app, inner)
    apis = _MurApis()
'''.strip()

NOTE = ("\n\nNote from the runtime: authentication is handled for you. Do not log in and do not pass access_token; "
        "the runtime fills in a valid access_token for every API that needs one.")


class Variant(Pager):
    name = "pager_auth"
    layer = "言語 (めくる) + OS (認証を持つ)"
    about = "pager に、OS がログインを済ませ access_token をモデルの引数と API の説明から消して差し込む形を重ねる (spec 2、2026-12-01)"

    def rewrite_code(self, code):
        return PAGER + "\n" + AUTH + "\n" + code

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages
