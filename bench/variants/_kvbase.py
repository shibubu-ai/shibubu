"""KV 差し込みの試作の共通部分 (計測 12、experiments/exp12-kv)。llama-server ではなく、C で書いた常駐プロセス kvserve を使う。
kvserve は llama.cpp に「位置の飛びを許す」改造 (experiments/exp7/llama-allow-pos-gaps.patch) を当てた libllama が要る。
  BENCH_KVSERVE   kvserve のパス (既定 experiments/exp12-kv/kvserve)
エンジンの設定 (モデル、スレッド 4、flash attention、温度 0、改行で止める) は plain と揃えている。

文書の KV は「問題ごとに」前もって作る (prep_ms に入れる)。LongBench は問題ごとに文書が違うので、使い回しはしていない。
ttft_ms は 会話の頭を読む + 作り置きの KV を戻して位置をずらす (+ 選んだトークンを計算し直す) + 質問を読む、の合計。"""
import json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))
import bfcl as _bfcl
ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..")
sys.path.insert(0, os.path.join(ROOT, "experiments", "exp12-kv"))
from kv import KV

_kv = {}


class KVBase:
    mode = "pre=none"
    layer = "ランタイム (KV)"

    def __init__(self, engine):
        self.e = engine
        m = engine.model
        if m not in _kv:
            _kv[m] = KV(m, binary=os.environ.get("BENCH_KVSERVE"))
        self.kv = _kv[m]

    def longqa(self, q):
        t = time.time()
        docs = [d + "\n" for d in q["docs"]]
        docs[-1] = docs[-1][:-1]
        o = self.kv.ask(self.mode, q["head"], docs, q["tail"])
        self.kv.clear()
        return {"answer": o["answer"], "prompt_tok": o["prompt_tok"], "gen_tok": o["gen_tok"],
                "prompt_ms": o["ttft_ms"], "gen_ms": o["gen_ms"], "ms": (time.time() - t) * 1000 - o["prep_ms"],
                "ttft_ms": o["ttft_ms"], "prep_ms": o["prep_ms"], "raw": "recomputed %d / %d doc tok" % (o["recomputed"], o["doc_tok"])}

    # BFCL: 道具の説明 (tools の 1 行ずつ) を、道具を入れた時点で KV にしておく想定 (SPEC 12.4 の R1、ReCache と同じ形)。
    # 道具 1 つ = 文書 1 つ。head は tools の前の決まった system 文、tail は tools の後ろから assistant の頭まで。
    def bfcl(self, q):
        t = time.time()
        prompt = self.e.apply_template(q["question"][0], tools=_bfcl.to_openai_tools(q["function"]))
        a = prompt.index("<tools>\n") + len("<tools>\n"); b = prompt.index("</tools>", a)  # 最初の </tools> は説明文の中にある
        head, mid, tail = prompt[:a], prompt[a:b], prompt[b:]
        docs = [l + "\n" for l in mid.split("\n") if l.strip()]
        o = self.kv.ask(self.mode + ",stop=eog,gen=256", head, docs, tail)  # text のときは全部を普通に読む
        self.kv.clear()
        calls = []
        for m in re.finditer(r"<tool_call>\s*(.*?)\s*(?:</tool_call>|$)", o["answer"], re.S):
            try:
                j = json.loads(m.group(1))
                calls.append({j["name"]: j.get("arguments", {})})
            except Exception:
                pass
        return {"calls": calls, "prompt_tok": o["prompt_tok"], "gen_tok": o["gen_tok"], "prompt_ms": o["ttft_ms"], "gen_ms": o["gen_ms"],
                "ms": (time.time() - t) * 1000 - o["prep_ms"], "prep_ms": o["prep_ms"], "ttft_ms": o["ttft_ms"],
                "raw": o["answer"][:600] + " | recomputed %d / %d" % (o["recomputed"], o["doc_tok"])}
