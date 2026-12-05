"""今のやり方 + 先読み (小さいモデルで当てる)。llama.cpp の投機的デコード (draft-simple)。
小さいモデルは環境変数 BENCH_DRAFT_MODEL (例: 8B に対して Qwen3-0.6B)。設定は llama.cpp の既定のまま。
0.6B 自身には小さいモデルがないので、CPU の 0.6B では回さない (4090 の日に 8B 以上で回す)。"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain


class Variant(Plain):
    name = "plain_draft"
    layer = "なし (基準 + llama.cpp の小さいモデルでの先読み)"
    stage = "基準 (先読み)"
    about = "plain に llama.cpp の投機的デコード (--spec-type draft-simple、小さいモデルは BENCH_DRAFT_MODEL、既定値) を足したもの"
    engine_args = (["--spec-type", "draft-simple", "-md", os.environ["BENCH_DRAFT_MODEL"]]
                   + (["-ngld", "99"] if "-ngl" in os.environ.get("BENCH_ENGINE_ARGS", "") else [])
                   if os.environ.get("BENCH_DRAFT_MODEL") else None)
