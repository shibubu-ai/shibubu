from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvgen"
    mode = "pre=gen"
    about = "文書ごとに、決まった短い頭 (system の一行) の後ろに置いて KV を作り、頭の分は捨てて並べる (APE の共通の前置き)。計算し直しなし"
