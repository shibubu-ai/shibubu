"""W16-1 + R11: 一覧はランタイムがめくり切り、使うアプリの API 名を用事の後ろに足す。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from stack import Stack


class Variant(Stack):
    name = "pager_apifilter"
    layer = "言語 (一覧をめくり切る) + OS (使うアプリの API だけ見せる)"
    about = "ふるいに残った pager と apifilter を重ねたもの"
    parts = ["apifilter", "pager"]
