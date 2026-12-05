from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvconcat"
    mode = "pre=none"
    about = "文書ごとに文脈なしで作った KV を、位置をずらして並べるだけ (計測 7 の続き 1)。計算し直しなし"
