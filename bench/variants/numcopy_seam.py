"""W2b の numcopy に、道具の名前の継ぎ目をトークンの境目まで戻す直しを入れた腕 (SPEC 13.8 の L13、lang/form.py の seam と同じ)。

Qwen3.5 の枠 <function=名前> では、言語が "=" まで書いて渡すと、語彙では "=list" が 1 トークンなので、モデルは学習で見ていない
並びの続きを書かされ、道具の名前を取り違える。ここでは継ぎ目をまたぐトークンの頭まで戻り、戻った文字は名前と一緒に文法で書かせる。
古い記録と混ぜないよう、札を分けた別の腕にする (numcopy の既定は替えない)。継ぎ目がトークンの境目に来る枠 (Qwen3) では numcopy と同じ。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from numcopy import Variant as Base


class Variant(Base):
    name = "numcopy_seam"
    about = Base.about + " (道具の名前の継ぎ目をトークンの境目に合わせる)"
    heal = True
