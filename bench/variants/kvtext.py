from variants._kvbase import KVBase


class Variant(KVBase):
    name = "kvtext"
    mode = "text"
    layer = "なし (kvserve で全部読む。plain との差はエンジンの差だけ)"
    about = "kvserve で全部を普通に読む。KV 試作と plain (llama-server) の間で、エンジンの違いがないかを見る対照"
