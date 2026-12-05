"""SPEC 20 章 Q1a: 道具の結果を「要る欄」の粗さで見せる。pager に重ねる。

モデルが API の結果 (一覧や dict) を print したとき、OS は値を OUT[i] にしまい、モデルには
件数、見分けの欄 (id、*_id、*name、title、*email。Q1 の「id と名前」の段)、次の呼び出しの引数になりうる欄 (そのアプリの API の引数の名前と同じ欄) だけを見せる。
残りの欄は名前だけ並べ、番地 (OUT[i]) を渡す。細かく読むのは、番地の値をコードで使うか、
1 要素だけを print する (要素や欄の値は API の結果そのものではないので、そのまま見える)。
粗さは決まりで決め、モデルに選ばせない。
- 「要る欄」の決め方: そのアプリの全 API の引数の名前と、3 つ以上のアプリに出てくる引数の名前 (password、email、
  name など)。AppWorld の道具の定義から機械的に集め (道具ごとの決め打ちなし)、前置きに埋め込む。
  定義は台の側で読むので、AppWorld の API 呼び出しは増えない。
- 粗く見せるのは、API の返り値そのもの (api_docs を除く) を print し、その文字が 400 字を超えるときだけ。
- 入れ子: 欄の値が dict や dict の一覧なら、その中の要る欄だけを残す。
用事の文面や値は使わない。会話の履歴には、モデルが書いたままのコードを戻す (shape と同じ代理)。
"""
import ast, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import Variant as Pager, PAGER
from shape import _Print

Q1 = '''
try:
    _mur_q1_ready
except NameError:
    _mur_q1_ready = True
    OUT = []
    _mur_q1_inner = apis
    _mur_q1_src = {}
    _mur_q1_params = __NEED__
    def _mur_q1_need(app):
        return _mur_q1_params.get(app, _mur_q1_params["*"])
    def _mur_q1_isneed(k, need):
        k = str(k)
        return k == "id" or k.endswith(("_id", "name", "title", "email")) or k in need
    def _mur_q1_coarse(v, need, depth=0):
        if isinstance(v, dict):
            out, hid = {}, []
            for k, x in v.items():
                if _mur_q1_isneed(k, need):
                    out[k] = x
                elif depth < 2 and isinstance(x, (dict, list)) and x:
                    c, _ = _mur_q1_coarse(x, need, depth + 1)
                    if c:
                        out[k] = c
                    else:
                        hid.append(k)
                else:
                    hid.append(k)
            return out, hid
        if isinstance(v, list):
            if v and all(isinstance(x, dict) for x in v):
                rows, hid = [], []
                for x in v:
                    c, h = _mur_q1_coarse(x, need, depth + 1)
                    rows.append(c)
                    for k in h:
                        if k not in hid:
                            hid.append(k)
                return rows, hid
            return v, []
        return v, []
    class _MurQ1App:
        def __init__(self, app, real):
            self._app = app
            self._real = real
        def __getattr__(self, name):
            f = getattr(self._real, name)
            app = self._app
            def call(*a, **k):
                r = f(*a, **k)
                if isinstance(r, (list, dict)):
                    _mur_q1_src[id(r)] = (app, r)
                return r
            return call
    class _MurQ1Apis:
        def __getattr__(self, app):
            r = getattr(_mur_q1_inner, app)
            return r if app == "api_docs" else _MurQ1App(app, r)
    apis = _MurQ1Apis()
    def __mur_show(*a, **k):
        if len(a) == 1 and not k and id(a[0]) in _mur_q1_src and _mur_q1_src[id(a[0])][1] is a[0] and len(str(a[0])) > 400:
            v = a[0]
            app = _mur_q1_src[id(v)][0]
            OUT.append(v)
            i = len(OUT) - 1
            c, hid = _mur_q1_coarse(v, _mur_q1_need(app))
            if not hid:
                print(*a)
                return
            head = ("list of %d items" % len(v)) if isinstance(v, list) else "dict"
            msg = "[%s. Shown: only id/name fields and fields usable as API arguments. Hidden fields: %s. The full value is in OUT[%d]; read hidden fields in code (e.g. OUT[%d][0][key]) or print a single item.]" % (
                head, ", ".join(map(str, hid)) or "none", i, i)
            print(msg)
            print(c)
        else:
            print(*a, **k)
'''.strip()

NOTE = ("\n\nNote from the runtime: when you print a whole API result that is long, the runtime shows only the item count, "
        "id/name fields and fields usable as API arguments, lists the hidden field names, and stores the full value in OUT[i]. "
        "Read hidden fields in code, or print a single item to see all its fields.")


def _need():
    """道具の定義から、アプリごとの「要る欄」の名前を作る (台の側で 1 回)。"""
    import collections
    from appworld.requester import _get_api_name_to_doc
    from appworld.apps import get_all_apps
    per, cnt = {}, collections.Counter()
    for a in get_all_apps():
        d = _get_api_name_to_doc(a, include_private_apis=False)
        per[a] = {p["name"] for v in d.values() for p in v.get("parameters", [])}
        cnt.update(per[a])
    common = {k for k, v in cnt.items() if v >= 3}
    drop = {"access_token", "page_index", "page_limit"}
    out = {a: sorted((s | common) - drop) for a, s in per.items()}
    out["*"] = sorted(common - drop)
    return out


Q1 = Q1.replace("__NEED__", "{%s}" % ", ".join("%r: set(%r)" % (a, v) for a, v in _need().items()))


def transform(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code
    return ast.unparse(_Print().visit(tree))


class Variant(Pager):
    name = "pager_q1field"
    layer = "言語 (一覧をめくり切る) + 言語 (結果は要る欄だけ見せ、元の値は番地で持つ)"
    about = "pager に、API の結果を件数・id・引数になる欄だけ見せる形を重ねる (SPEC 20 章 Q1a)"

    def rewrite_code(self, code):
        t = transform(code)
        if t is code:  # 壊れたコードはそのまま (エラーはモデルが見る)
            return PAGER + "\n" + code
        return PAGER + "\n" + Q1 + "\n" + t

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages
