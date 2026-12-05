"""pager_h23 に H20d を重ねる (spec 2 の指定、2026-12-01)。説明は _h20d.py と pager_h23.py。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from _h20d import wrap
from pager_h23 import Variant as Base

Variant = wrap(Base, "pager_h23_h20d")
