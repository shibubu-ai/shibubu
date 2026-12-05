"""numcopy_seam に、値の後の区切りもトークンの境目まで延ばす直しを足した腕 (guided.heal_terms)。

Qwen3.5 の枠では区切りを "\n</parameter>\n<p" で止めていたので、次の鍵へ進むにはモデルが学習で見ない "p" の 1 トークンを
書く必要があり、閉じる側 ("/") が勝って任意の引数を一度も足さなかった (Qwen3.5-0.8B、BFCL dev、2026-12-01)。
古い記録と混ぜないよう札を分ける。区切りの境目が合っている枠 (Qwen3) では numcopy_seam と同じ。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from numcopy_seam import Variant as Base


class Variant(Base):
    name = "numcopy_seam2"
    about = Base.about + " (値の後の区切りもトークンの境目まで延ばす)"
    heal_terms = True
