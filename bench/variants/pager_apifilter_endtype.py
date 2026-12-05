"""W16-1 + R11 + W16-3: pager_apifilter に、終わりの申告の型を合わせる endtype を足したもの。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from stack import Stack


class Variant(Stack):
    name = "pager_apifilter_endtype"
    layer = "言語 (一覧をめくり切る、終わりの型) + OS (使うアプリの API だけ見せる)"
    about = "ふるいに残った pager、apifilter、endtype を重ねたもの"
    parts = ["apifilter", "endtype", "pager"]
