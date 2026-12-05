"""pager_h23 に pager_index2 の索引と案内を重ねる (SPEC 20.4 X1、spec 2 の決め 2026-12-01 10:48Z)。

一覧はランタイムがめくり切り、where/order/top で OS が当たった行だけ返す。ページのある API の 10 件超の一覧を
print すると、件数・最初の 3 件・where の例 1 行に替える (pager_index2)。依頼文がやる用事なら、complete_task の答えを
ランタイムが外す (pager_h23)。前置きは pager_index2 の物を使い、H23 の前置きはその上に足す (どちらも同じ名前の
_mur_real_apis と _MurApis を使う)。用事の答えは見ない。
"""
import ast, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_index2 import Variant as Index2, INDEX2, HINT
from pager_h23 import ACTION_PRELUDE, kind_v2
from shape import _Print


class Variant(Index2):
    name = "pager_h23_index2"
    layer = "言語 (めくり切る + 答えの形) + OS (索引と案内)"
    about = "pager_h23 に pager_index2 の索引 (where/order/top) と大きな一覧の案内を重ねる"
    kind = None

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    self.kind = kind_v2(hits[-1])
        return super().rewrite_messages(messages)

    def rewrite_code(self, code):
        pre = INDEX2 + ("\n" + ACTION_PRELUDE if self.kind == "action" else "")
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return pre + "\n" + code
        return pre + "\n" + HINT + "\n" + ast.unparse(_Print().visit(tree))
