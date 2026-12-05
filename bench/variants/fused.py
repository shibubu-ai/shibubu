"""W7 の最小版: モデルの出力の「語彙」を、道具・鍵・依頼文の位置まで広げる (学習あり。モデルは凍結)。

各ステップでモデルの計算 1 回 (最後の隠れ状態 1 つ) が、次のどれか 1 つを選ぶ:
  - 返答の頭と各呼び出しの後:  {やめる, 道具 1..K}           (呼ぶかどうか・いくつ呼ぶかも、ここで決まる)
  - 任意の鍵:                  {閉じる, 残りの鍵}
  - 値 (文字列・整数・小数):   依頼文の (どこから, どこまで) を写す、または「写せない」
写せない値と、決まった値の一覧 (enum)・真偽・配列だけは、guided と同じ型の文法でモデルに書かせる。
括弧、キー名、必須の鍵の順は言語が書く。道具トークン・鍵トークン・位置トークンは、プロンプトを読んだときの隠れ状態から
学習した写像で作る (BFCL は問題ごとに道具が違うため、固定の語彙を足す形にはできない)。頭は dev の問題だけで学習。
選ぶ計算 1 回を書いたトークン 1 つと数える。隠れ状態を取るための読み直しは feat_tok / feat_ms に記録し、合計時間 ms には入る。
prompt_tok は、本来の実装で読む量 (最初のプロンプト + 言語が足した文字の分) を数える。
"""
import json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "learned"))
from variants.guided import _val, RULES
from feats import FeatServer
from heads import Heads
import calls as C

MAX_CALLS = 8


class Variant:
    name = "fused"
    layer = "言語 M の最小版 (W7: 道具・鍵・写す位置を語彙に)"
    about = "呼ぶか・どの道具か・どの任意の鍵か・依頼文のどこを写すかを、凍結したモデルの隠れ状態の上の学習した頭で 1 回ずつ選ぶ。写せない値だけ型の文法で書く (dev だけで学習)"

    def __init__(self, engine):
        self.e = engine
        self.fs = FeatServer(engine.model)
        self.h = Heads()

    def _state(self, text, acc):
        h, _ = self.fs.states(text)
        acc["prompt_tok"] += max(0, len(h) - acc["_last_len"])  # キャッシュがあれば読むのは増えた分だけ
        acc["_last_len"] = len(h)
        return h[-1]

    def _gen(self, prompt, grammar, acc):
        r = self.e.complete(prompt, n_predict=128, grammar=grammar, stop=["<|im_end|>"])
        t = r["timings"]
        acc["gen_tok"] += t["predicted_n"]; acc["gen_ms"] += t["predicted_ms"]
        acc["prompt_ms"] += t["prompt_ms"]; acc["turns"] += 1
        return r["content"]

    def bfcl(self, q):
        t0 = time.time()
        f0, m0 = self.fs.tok, self.fs.ms
        acc = {"prompt_tok": 0, "gen_tok": 0, "prompt_ms": 0.0, "gen_ms": 0.0, "turns": 1, "_last_len": 0}
        fns = q["function"]
        tools, sch = C.schema(fns)
        p = self.e.apply_template(q["question"][0], tools=tools)
        ctx = C.context(self.fs, p, fns)
        acc["prompt_tok"] = self.fs.tok - f0  # 最初にプロンプトを全部読む
        acc["_last_len"] = acc["prompt_tok"] - 1
        order = [f["name"] for f in fns]
        TV = [ctx["tools"][n] for n in order]
        calls, done, h = [], "", ctx["d0"]
        while len(calls) < MAX_CALLS:
            c = self.h.choose("dec", h, TV); acc["gen_tok"] += 1
            if c == 0:
                break
            name = order[c - 1]
            s = sch[name]
            out = done + ("\n" if done else "") + C.call_head(name)
            args, first = {}, True

            def value(k):
                nonlocal out, first
                out += ("" if first else ", ") + json.dumps(k) + ": "
                pr = s["props"][k]
                t = C.ptype(pr)
                v = None
                if t in C.COPY_TYPES:
                    hv = self._state(p + out, acc)
                    sp = self.h.copy(hv, ctx["U"]); acc["gen_tok"] += 1
                    if sp is not None:
                        v = C.from_span(C.span_text(ctx, *sp), t)
                        if t == "string" and not isinstance(v, str):
                            v = str(v)
                        if t in ("integer", "number") and isinstance(v, str):
                            v = None  # 数が写せなかった: 書かせる
                if v is None:
                    txt = self._gen(p + out, 'root ::= " " ' + _val(pr) + ' ("," | "}")\n' + RULES, acc).strip()
                    txt = txt[:-1]  # 文法で最後に区切りを 1 文字書かせている (数が止まらないのを防ぐ)。区切りは言語が書くので捨てる
                    try:
                        v = json.loads(txt)
                    except ValueError:
                        v = txt
                args[k] = v
                out += C.val_text(v); first = False

            for k in s["req"]:
                value(k)
            remaining = [k for k in s["opt"] if k in ctx["keys"].get(name, {})]
            while remaining:
                hk = self._state(p + out, acc)
                j = self.h.choose("kdec", hk, [ctx["keys"][name][k] for k in remaining]); acc["gen_tok"] += 1
                if j == 0:
                    break
                k = remaining.pop(j - 1)
                value(k)
            out += "}}\n</tool_call>"
            done = out
            calls.append({name: args})
            h = self._state(p + done, acc)
        acc.pop("_last_len")
        return dict(acc, calls=calls, ms=(time.time() - t0) * 1000, feat_tok=self.fs.tok - f0, feat_ms=self.fs.ms - m0,
                    raw=done[:600])

    def __del__(self):
        try:
            self.fs.stop()
        except Exception:
            pass
