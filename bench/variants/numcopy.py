"""W2b: copy (W2 + W6a) の数の候補を、書き方が違うだけの数にも広げる。

BFCL dev の正解で、数の引数の 10.5% は依頼文に書き方を変えて出てくる ("300K"、"$20"、"1,000"、"five"、"5%" → 0.05)。
copy の数の候補は前後に文字が付いた数を拾わないので、そこは自由に書く道に落ちていた (bench/w17b_count.py)。
足したもの (P14): 数の型の引数の候補に、桁区切りを外した数、文字に続く数、数の英単語、百分率を 100 で割った数を足す。
数の型だけで決まる変換に限り、道具の名前や説明は見ない。自由に書く道は copy と同じく残す。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from spancopy import Variant as Copy


class Variant(Copy):
    name = "numcopy"
    layer = "言語 (呼び出しの層) + OS (依頼文から写す、数は書き方の違いも拾う)"
    stage = "W2b"
    about = "W2b: copy の数の候補に、書き方が違うだけの数 (桁区切り、単位つき、英単語、百分率) を足したもの"
    loose_nums = True
