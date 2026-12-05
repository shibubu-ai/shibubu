"""W6b: 道具は 1 回の計算で選ぶ (学習あり。モデルは凍結)。

guided (W1) と全く同じで、「どの道具か」だけを差し替える。guided はモデルに道具の名前を文法つきで数トークン書かせるが、
ここでは <tool_call> を読んだ直後の隠れ状態 1 つと、各道具の定義を読み終えた位置の隠れ状態から、学習した双線形の点数で
道具を 1 つ選ぶ (ToolkenGPT の「道具トークン」を、問題ごとに違う道具でも使えるよう、道具の説明を読んだ状態から作る形)。
頭は BFCL の調整用 (dev) の問題だけで学習 (bench/learned/train.py)。選ぶ計算 1 回を書いたトークン 1 つと数える。
隠れ状態を取るための読み直し (同じモデルのもう 1 つのプロセス) は feat_tok / feat_ms に別に記録し、合計時間 ms には入る。
"""
import os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "learned"))
from variants import guided
from feats import FeatServer
from heads import Heads
import calls as C


class Variant(guided.Variant):
    name = "toolken"
    layer = "言語 + 学習した道具トークン (W6b)"
    about = "W1 (guided) と同じ。道具の選択だけ、凍結したモデルの隠れ状態の上の学習した頭で 1 回で選ぶ (dev だけで学習)"

    def __init__(self, engine):
        super().__init__(engine)
        self.fs = FeatServer(engine.model)
        self.h = Heads()

    def choose_name(self, p, out, fns, acc, at=None):
        t0, m0 = self.fs.tok, self.fs.ms
        ctx = C.context(self.fs, p, fns)
        h = ctx["name0"] if at.count("<tool_call>") <= 1 else self.fs.states(p + at)[0][-1]  # 2 つ目以降の呼び出しは、その呼び出しの始まりの直後
        i = self.h.choose("name", h, [ctx["tools"][f["name"]] for f in fns])
        acc["gen_tok"] += 1
        acc["feat_tok"] = acc.get("feat_tok", 0) + self.fs.tok - t0
        acc["feat_ms"] = acc.get("feat_ms", 0) + self.fs.ms - m0
        return fns[i]["name"]

    def __del__(self):
        try:
            self.fs.stop()
        except Exception:
            pass
