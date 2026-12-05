"""pager_h23b_h20b に H20d を重ねる。説明は _h20d.py。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _h20d import wrap
from pager_h23b_h20b import Variant as Base

Variant = wrap(Base, "pager_h23b_h20b_h20d")
