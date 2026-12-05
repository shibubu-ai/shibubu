"""pager (W16-1) に H17 の形の門を重ねた腕 (spec 2 の指示、2026-12-01)。門の前置きが先に走って本物の apis を包み、pager がその外を包む。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from stack import Stack


class Variant(Stack):
    name = "pager_h17gate"
    layer = "言語 (一覧をめくり切る) + OS (終わりの申告の門、H17 の形)"
    about = "6 件で残った pager に、H17 の形の門を重ねたもの"
    parts = ["pager", "h17gate"]
