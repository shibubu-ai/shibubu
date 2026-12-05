"""pager_h23 の 2 回目 (同じ腕の回の間のぶれを測る。札を別にして返事を作り直す)。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as Base


class Variant(Base):
    name = "pager_h23_r2"
