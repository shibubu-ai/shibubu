from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvblend"
    mode = "pre=none,sel=hkvd,r=0.15,layer=1"
    about = "CacheBlend: 文脈なしで作った KV を並べ、1 層目の V のずれが大きいトークン 15% を全層で計算し直す (計測 7 の続き 4)"
