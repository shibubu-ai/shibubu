"""今のやり方 + 先読み (文脈から続きを当てる)。llama.cpp に今ある n-gram の投機的デコード (ngram-mod、既定の設定のまま)。
spec スレッドの頼み: 書く側の得を言うには、今のエンジンにある先読みを入れた「今のやり方」にも勝つ必要がある。
設定は llama.cpp の既定から動かさない (評価用の問題で合わせない)。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain


class Variant(Plain):
    name = "plain_ngram"
    layer = "なし (基準 + llama.cpp の n-gram 先読み)"
    stage = "基準 (先読み)"
    about = "plain に llama.cpp の n-gram 投機的デコード (--spec-type ngram-mod、既定値) を足したもの"
    engine_args = ["--spec-type", "ngram-mod"]
