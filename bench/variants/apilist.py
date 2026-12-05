"""R16: 変わらないのに途中で引いている文 (API の一覧) を、前置きに寄せる (AppWorld)。

4B の記録では、道具の結果の半分は 2,000 トークンを超える 5 つの結果で、ほぼ API の説明の一覧だった (SPEC 12.13)。
一覧は用事によらず変わらない。途中で引くと毎回新しく読むが、前置きに置けば、用事をまたいで使い回せる
(基準のモデル Qwen3.5 は混成で、使い回せるのは前置きだけ)。

足したもの (P14): 指示文 (最初の発言) の直後に、全アプリの API の名前と 1 行の説明を固定で足す。
一覧は data/api_docs/standard の定義から機械的に作る (説明の最初の 1 文)。用事ごと・道具ごとの決め打ちはしない。
R11 (用事ごとにモデルが選んだアプリだけを見せる) と同じ用事で比べる。道具が多いと正しさが落ちる公開値があるので、落ちた件数も見る。
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape


def api_list():
    d = os.path.join(os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld")), "data", "api_docs", "standard")
    lines = []
    for f in sorted(os.listdir(d)):
        if not f.endswith(".json"):
            continue
        docs = json.load(open(os.path.join(d, f)))
        one = lambda v: (v.get("description") or "").split(". ")[0].strip().rstrip(".")
        lines.append(f[:-5] + ": " + "; ".join("%s - %s" % (k, one(v)) for k, v in docs.items()))
    return ("\n\nAll available APIs (app: api - one-line description). Use apis.api_docs.show_api_doc(app_name=..., api_name=...) "
            "for parameters and responses:\n" + "\n".join(lines) + "\n")


class Variant(Shape):
    name = "apilist"
    layer = "OS (変わらない道具の一覧を前置きに寄せる)"
    about = "R16: 指示文の直後に全アプリの API の名前と 1 行の説明を固定で置き、途中で一覧を引かなくてよくする"

    def __init__(self, engine):
        super().__init__(engine)
        self._block = api_list()

    def rewrite_code(self, code):
        return code

    def rewrite_messages(self, messages):
        if messages and self._block not in (messages[0].get("content") or ""):
            messages[0]["content"] = (messages[0].get("content") or "").rstrip("\n") + self._block + "\n"
        return messages
