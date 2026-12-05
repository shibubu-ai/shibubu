"""MoE の置き場: 専門家は CPU 側に置き、よく使う専門家を GPU のキャッシュ (llama.cpp の --moe-cache-mib、
CRF つきの LRU) に入れる。外れの一部は CPU で計算する (--moe-cache-cpu-share)。混成 C から SSD の段と先読みを除いたもの。
大きさは環境変数 MOE_CACHE_MIB (既定 16000)、CPU の分担は MOE_CACHE_CPU_SHARE (既定 0.5)。
実験 8 の模擬では、外れを RAM から GPU へ運ぶより CPU で計算したほうが速い (1 トークンの生成のとき)。"""
import os
from variants.plain import Variant as Plain


class Variant(Plain):
    name = "moe_cache"
    layer = "OS (専門家の置き場: GPU キャッシュ + CPU)"
    about = "専門家は RAM、よく使う分を GPU キャッシュ、外れの一部は CPU で計算 (--moe-cache-mib)"
    engine_args = ["--n-cpu-moe", "999", "--moe-cache-mib", os.environ.get("MOE_CACHE_MIB", "16000"),
                   "--moe-cache-cpu-share", os.environ.get("MOE_CACHE_CPU_SHARE", "0.5")]
