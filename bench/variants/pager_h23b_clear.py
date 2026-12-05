"""pager + H23b (OS が答えを空に直して通す形)。説明は _h23b.py。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _h23b import Base


class Variant(Base):
    name = "pager_h23b_clear"
    mode = "clear"
    layer = "言語 (めくる) + OS (答えの形の門、空に直す)"
    about = "pager に、状態を変えたのに読んだ値に無い答えを付けた申告を 答えを外して通す門 (H23b) を重ねる"
