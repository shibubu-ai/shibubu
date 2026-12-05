"""ToolSpec 型 (出力を変えない投機) の、学習なしで手に入る一番近い形。
基準 (plain) とまったく同じ呼び方で、llama-server の n-gram 投機 (ngram-simple、プロンプトの中の同じ並びを下書きにする) を入れる。
プロンプトには道具の説明 (キー名、道具名) と依頼文があるので、キー名や写せる値はここから下書きされ、本体のモデルが 1 回の計算でまとめて確かめる。
下書きが外れたら本体の答えを使うので、出力は plain と同じ (温度 0)。違いは速さだけになるはず。
W2 (copy) との違い: copy は候補を絞ってモデルに選ばせ、決まった所はモデルに計算させない (出力は変わりうる)。lookup は出力を変えず、確かめる計算は残る。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain


class Variant(Plain):
    name = "lookup"
    layer = "エンジン (投機、出力を変えない)"
    stage = "基準 (先読み)"
    about = "plain と同じ呼び方に、llama-server の n-gram 投機 (プロンプトの同じ並びを下書きにする) を入れたもの。ToolSpec 型の比較相手"
    engine_args = ["--spec-type", "ngram-simple", "--spec-draft-n-max", "16"]
