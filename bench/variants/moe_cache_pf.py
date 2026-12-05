"""moe_cache に murasaki の 2 つの手を足したもの (実験 10 の llama.cpp パッチが要る、BENCH_LLAMA_SERVER で差し替え)。
- 次の層の先読み: 層 l の振り分け器の入力を層 l+1 の振り分け器に通し、当たりそうな専門家を別の流れで先に GPU へ送る
- 使われ方を残す: 終了時に専門家の CRF をファイルに書き、起動時に読んでキャッシュを埋める (MOE_CACHE_STATE、既定は一時ファイル)
専門家は省かないので、出力は moe_cache と同じはず (種目 gen で確かめる)。"""
import os, tempfile
from variants.moe_cache import Variant as MoeCache


class Variant(MoeCache):
    name = "moe_cache_pf"
    layer = "OS (専門家の置き場: GPU キャッシュ + 先読み + 使われ方を残す)"
    about = "moe_cache + 次の層の先読み (別の流れ) + 使われ方の保存と読み込み (実験 10 のパッチ)"
    engine_env = {"LLAMA_MOE_CACHE_PREFETCH": "2",
                  "LLAMA_MOE_CACHE_STATE": os.environ.get("MOE_CACHE_STATE", os.path.join(tempfile.gettempdir(), "murasaki-moe-cache.state"))}
