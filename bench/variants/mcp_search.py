"""A1 の強い基準 (SPEC P4): MCP の今の最良の使い方の 1 つ、「道具を探して絞る」形。
tools/list で全部を取ったあと、依頼文と道具の名前・説明の語の重なり (BM25 に近い単純な点) で上位 K 個だけをモデルに見せる。
K は既定 3 (Anthropic の tool search や MCP の gateway が候補を数個に絞るのと同じ考え。評価用の問題で K を合わせない)。
BFCL は 1 問の道具が 1〜4 個と少ないので、差が出ないかもしれない。"""
import math, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from mcp import Variant as MCP

K = int(os.environ.get("BENCH_MCP_TOPK", "3"))


def words(s):
    return [w for w in re.findall(r"[a-z0-9]+", s.lower().replace("_", " ").replace(".", " ")) if len(w) > 2]


class Variant(MCP):
    name = "mcp_search"
    stage = "MCP-1 (基準、MCP 越しで道具を絞る)"
    layer = "なし (今の最良: MCP 越しで道具を探して絞る)"
    about = "mcp に、依頼文と道具の説明の語の重なりで上位 %d 個だけを見せる絞り込みを足したもの" % K

    def pick(self, q, tools):
        if len(tools) <= K:
            return tools
        qw = set(words(" ".join(m["content"] for m in q["question"][0])))
        docs = [words(t["function"]["name"] + " " + t["function"]["description"]) for t in tools]
        df = {w: sum(w in set(d) for d in docs) for w in qw}
        score = [sum(math.log(1 + len(docs) / (1 + df[w])) for w in set(d) & qw) for d in docs]
        keep = sorted(range(len(tools)), key=lambda i: -score[i])[:K]
        return [tools[i] for i in sorted(keep)]
