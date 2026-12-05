"""pager + H23b (差し戻す形) + H20b (同じ読みの 3 回目は実行せず、前の結果を一言つきで返す)。説明は _h23b.py。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _h23b import Base


class Variant(Base):
    name = "pager_h23b_h20b"
    mode = "back"
    repeat = True
    layer = "言語 (めくる) + OS (答えの形の門、同じ読みのくり返しを切る)"
    about = "pager + H23b に、同じ引数の同じ読みが 3 回目に来たら実行せず前の結果を返す形 (H20b) を重ねる"
