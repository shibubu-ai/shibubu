"""pager_h23 の _ln 版: 前置きによる traceback の行番号のずれを外す (lnfix.py)。実行とモデルのコードは pager_h23 と同じ。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from lnfix import LnMixin
from pager_h23 import Variant as Base


class Variant(LnMixin, Base):
    name = "pager_h23_ln"
