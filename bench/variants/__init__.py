"""試作 (variant) の登録。

試作は 1 ファイル 1 クラス。クラスは name と、対応する課題ごとのメソッドを持つ。
  bfcl(q)   -> {"calls": [{name: {args}}], "prompt_tok", "gen_tok", "ms", "raw"}
  longqa(q) -> {"answer": str, "prompt_tok", "gen_tok", "ms", "ttft_ms", "prep_ms"}
  gen(q)    -> {"tokens": [int], "prompt_tok", "gen_tok", "ms", "tok_s"}
コンストラクタは engine (bench.engine.Engine) を受け取る。エンジンの起動引数を変えたい試作は
クラス属性 engine_args = [...] を置く (計測台がその試作用にエンジンを立て直す)。
"""
import importlib, pkgutil, os

# ファイル名が標準ライブラリと重なる試作の別名 (variants の場所が sys.path に入るので、copy.py は import copy を横取りしていた)
ALIAS = {"copy": "spancopy"}


def load(name):
    mod = importlib.import_module("variants." + ALIAS.get(name, name))
    return mod.Variant

def names():
    return [m.name for m in pkgutil.iter_modules([os.path.dirname(__file__)])]
