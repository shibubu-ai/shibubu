"""箱 C: 先行手法 FullCodeReflexion (AppWorld 原典)。モデルへの口は plain と同じ。腕は appworld_run.py の --mode fullcodereflexion。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain


class Variant(Plain):
    name = "fullcodereflexion"
    layer = "足場 (全部を 1 つのコードで書き、失敗の追跡文で書き直す)"
    stage = "先行手法"
    about = "AppWorld 原典の FullCodeReflexion: 1 回で全コードを書き、失敗したら追跡文を見せて新しい世界で書き直す"
    appworld_extra_args = ["--mode", "fullcodereflexion", "--max-tokens", "2048"]  # 1 回で全コードを書くので上限を倍にする (react は公式の 1024)
