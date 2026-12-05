"""MoE の置き場の基準 (Strata 型に近い): 専門家を全部 CPU 側 (RAM、入らない分は mmap で SSD) に置き、CPU で計算する。
注意と共有部分は GPU。llama.cpp の --n-cpu-moe。出力は plain と同じはず (gen の一致で確かめる)。"""
import os
from variants.plain import Variant as Plain


class Variant(Plain):
    name = "moe_cpu"
    layer = "OS (専門家の置き場: 全部 CPU)"
    about = "専門家を全部 RAM に置き CPU で計算 (--n-cpu-moe 999)"
    engine_args = ["--n-cpu-moe", "999"]
