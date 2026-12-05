from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvgenblend"
    mode = "pre=gen,sel=hkvd,r=0.15,layer=1"
    about = "kvgen (決まった短い頭の後ろで作った KV) に、CacheBlend のずれ選び 15% の計算し直しを足す"
