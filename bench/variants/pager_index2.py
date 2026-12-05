"""X1 の直し pager_index2 (SPEC 20.4、spec 2 の決め 2026-12-01 06:46Z): pager_index に、大きな一覧を print したときの案内を重ねる (AppWorld)。

pager_index だけでは、4B は 140 往復で where を一度も書かなかった (bench/results/aw-x1)。
この腕では、モデルが dict の一覧 (10 件超) を print したとき、OS は全部を見せず、
件数、各要素のキー、最初の 3 件、そして「同じ API を where で呼び直せば当たった行だけ返る」という例 1 行を print する。
一覧の値はモデルの変数に残るので、コードではそのまま使える (全件が要るならコードで扱うか、where で絞る)。
小さい結果と、一覧でない結果はそのまま print する。
道具ごとの決め打ちはしない。用事の文面や値は使わない。API の呼び出しは足さない (めくる分を除く)。
"""
import ast, os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_index import Variant as Index, INDEX
from shape import _Print

MIN_ITEMS = int(os.environ.get("INDEX2_MIN_ITEMS", "10"))  # これより多い一覧は案内に替える

HINT = '''
try:
    _mur_hint_ready
except NameError:
    _mur_hint_ready = True
    _mur_hint_stats = {"hinted": 0}
    def __mur_show(*a, **k):
        v = a[0] if len(a) == 1 and not k else None
        if isinstance(v, _MurList) and len(v) > __MIN__ and all(isinstance(x, dict) for x in v):
            _mur_hint_stats["hinted"] += 1
            keys = list(v[0])
            msg = "[list of %d items; each item is a dict with keys: %s. Showing the first 3 only.]" % (len(v), ", ".join(map(str, keys[:20])))
            for j, item in enumerate(v[:3]):
                msg += "\\nItem %d: %s" % (j, str(item)[:300])
            k0 = keys[1] if len(keys) > 1 else keys[0]
            ex = v[0].get(k0)
            ex = ex if isinstance(ex, (str, int, float, bool)) else "..."
            msg += ("\\nThe whole list is still in your variable. To read only the items you need, call the same API again "
                    "(without page_index) with a filter, e.g. where={%r: %r}, or where={%r: {\\"contains\\": \\"...\\"}}, "
                    "order=\\"-<field>\\", top=N." % (k0, ex, k0))
            print(msg)
        else:
            print(*a, **k)
'''.replace("__MIN__", str(MIN_ITEMS)).strip()


# 案内は、ページのある API が返した一覧 (where が効く物) にだけ出す。
# 最初の版は api_docs の一覧にも出してしまい、4B は道具の一覧を読めず同じ呼び出しを 50 往復くり返した (cf6abd2 の 3 件)。
INDEX2 = INDEX.replace("return list(out)", "return _MurList(out)").replace(
    "return _mur_query(out, where, order, top)", "return _MurList(_mur_query(out, where, order, top))").replace(
    "    _mur_index_ready = True\n", "    _mur_index_ready = True\n    class _MurList(list):\n        pass\n", 1)
assert INDEX2.count("_MurList") == 3


def transform(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return INDEX2 + "\n" + code
    return INDEX2 + "\n" + HINT + "\n" + ast.unparse(_Print().visit(tree))


class Variant(Index):
    name = "pager_index2"
    layer = "言語 (一覧をめくり切る) + OS (索引、10 件超の一覧の print には件数と where の例を返す)"
    about = "pager_index に、ページのある API が返した 10 件超の dict の一覧を print したら件数・キー・最初の 3 件・where の例 1 行だけ見せる案内を重ねる (X1 の直し)"

    def rewrite_code(self, code):
        return transform(code)
