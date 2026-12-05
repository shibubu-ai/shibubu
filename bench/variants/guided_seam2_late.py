"""guided_seam2 に、「説明の文 → 呼び出し」の形を通す直しを足した腕 (guided.late_call)。

guided は 1 トークン目で呼ぶかを決めるので、plain が説明の文を書いてから呼ぶ問題で呼ばなかった (Qwen3.5-0.8B、BFCL dev の 2 問、
2026-12-01)。1 トークン目が呼び出しでなければ 256 トークンまで自由に書かせ、呼び出しの始まりが出たらそこから guided で続ける。
呼ばない問題 (irrelevance) では 256 トークンまで書くので、書くトークンは増える。古い記録と混ぜないよう札を分ける。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from guided_seam2 import Variant as Base


class Variant(Base):
    name = "guided_seam2_late"
    about = Base.about + " (1 トークン目で呼ばなくても、文の後の呼び出しを拾う)"
    late_call = True
