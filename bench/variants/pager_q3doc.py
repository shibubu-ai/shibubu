"""SPEC 20 章 Q3: 道具の説明を粗くする (名前と引数の名前と型だけ)。pager に重ねる。

AppWorld の ReAct コードエージェントは、apis.api_docs.show_api_doc(...) の出力 (説明文、引数ごとの説明と制約、
返り値の形) を読んでから呼ぶ。4B が新しく読んだ量の 28% がこの説明 (SPEC 20 章 Q0、inventor の数え)。
この腕は、show_api_doc の返り値を「名前と、引数の名前と型だけ」に落とす (お手本が使った API で全文の 13.0%)。
全文は show_api_doc(..., full=True) で読める (粗くしすぎたら、読み直しの往復 1 回で戻せる。SPEC 20.1)。
粗さは決まりで決め、モデルに選ばせない (既定は粗い)。show_api_descriptions (API 名と 1 行の説明の一覧) は変えない。
pager の前置きは本物の api_docs を直接使うので、めくる判定は変わらない。用事の文面や値は使わない。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import Variant as Pager, PAGER

Q3 = '''
try:
    _mur_q3_ready
except NameError:
    _mur_q3_ready = True
    _mur_q3_inner = apis
    class _MurQ3Docs:
        def __init__(self, real):
            self._real = real
        def __getattr__(self, name):
            f = getattr(self._real, name)
            if name != "show_api_doc":
                return f
            def call(*a, full=False, **k):
                d = f(*a, **k)
                if full or not isinstance(d, dict) or "parameters" not in d:
                    return d
                return {"name": "%s.%s" % (d.get("app_name", k.get("app_name", "")), d.get("api_name", k.get("api_name", ""))),
                        "params": [[p.get("name"), p.get("type")] for p in d.get("parameters", [])]}
            return call
    class _MurQ3Apis:
        def __getattr__(self, app):
            r = getattr(_mur_q3_inner, app)
            return _MurQ3Docs(r) if app == "api_docs" else r
    apis = _MurQ3Apis()
'''.strip()

NOTE = ("\n\nNote from the runtime: apis.api_docs.show_api_doc returns only the API name and its parameter names and types. "
        "To read the full documentation (descriptions, constraints, defaults, response schema), call it with full=True.")


class Variant(Pager):
    name = "pager_q3doc"
    layer = "言語 (一覧をめくり切る) + 言語 (道具の説明を名前と型だけ見せる)"
    about = "pager に、show_api_doc を名前と引数の名前と型だけに落とす形を重ねる (SPEC 20 章 Q3)。全文は full=True"

    def rewrite_code(self, code):
        return PAGER + "\n" + Q3 + "\n" + code

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages
