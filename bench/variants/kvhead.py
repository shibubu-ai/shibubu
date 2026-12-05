from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvhead"
    mode = "pre=head"
    about = "文書ごとに、決まった会話の頭 (head) の後ろに置いて KV を作り、頭の分は捨てて並べる。計算し直しなし。頭はどの問題でも同じなので、作り置きの時点で分かっている"
