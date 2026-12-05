"""W16 腕 2: 腕 1 (一覧を最後までめくる) に加えて、大きな結果は OS が値として持ち、モデルには件数と最初の 1 件の形だけ見せる。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import Variant as Pager, PAGER
from shape import transform


class Variant(Pager):
    name = "pager_shape"
    layer = "言語 (一覧を最後までめくる) + OS (結果を値として持ち、形だけ見せる)"
    about = "W16 腕 2: pager に shape を重ねたもの"

    def rewrite_code(self, code):
        return PAGER + "\n" + transform(code)
