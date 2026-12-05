"""pager + H23b (差し戻す形)。説明は _h23b.py。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _h23b import Base


class Variant(Base):
    name = "pager_h23b_back"
    mode = "back"
    layer = "言語 (めくる) + OS (答えの形の門、差し戻す)"
    about = "pager に、状態を変えたのに読んだ値に無い答えを付けた申告を 1 回差し戻す門 (H23b) を重ねる"
