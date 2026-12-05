"""combo4 (2026-12-03、spec 2 の指定): pager_h23 + view_v3 + U1c の 3 つ重ね。
U1c = combo3 の手順の使い回し (エラーなしの往復のコード + 最後を全部、保存の前に新しい世界で流し直して出力が同じと確かめる。指示文の見本の往復は混ぜない)。
view_v3 = 大きい print を短い見せ方にして取っ手 hN で持つ。流し直しは view_v3 の前置きも付けて、実際の実行と同じ出力を出す。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
import pager_h23_u1c as U
from pager_h23 import PAGER, ACTION_PRELUDE
from pager_h23_view3 import Variant as V3, VIEW_PRELUDE


class Variant(U.Variant, V3):
    name = "pager_h23_view3_u1c"
    layer = V3.layer + " + 手順の使い回し (U1c)"
    about = "pager_h23 + view_v3 + U1c (流し直して確かめた自分の手順を同じ型の次の用事に見せる) (combo4)"

    def _prelude(self, tid):
        return PAGER + ("\n" + ACTION_PRELUDE if self.kind_of.get(tid) == "action" else "") + "\n" + VIEW_PRELUDE
