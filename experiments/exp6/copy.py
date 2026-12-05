"""計測 6: 引数の書き写しを、モデルに 1 トークンずつ作らせずに済むか。
計測 3〜5 の 20 問では、文字列の引数はすべて依頼文の連続した単語の並び (部分) だった。
そこで、文字列の引数は「依頼文の連続した単語の並び」から選ばせる。
候補が 1 つに絞れた部分はモデルに生成させず、そのまま書き足す (読み込みとして一度に処理される)。
モデルに聞くのは、候補が分かれる所の 1 トークンだけ。SGLang の jump-forward と同じ考え方を、
「依頼文から写す」という候補の作り方と組み合わせたもの。

  G: 計測 5 の T2 と同じ (短い形式を文法で強制し、全部生成させる)
  J: 道具名と引数を候補から選ばせ、決まった部分は書き足す
  J3: 候補をトークンの並びとして扱い、まるごとのトークンだけ書き足す (切れ目をモデルの学習どおりに保つ)
  J2: J と同じだが、各選択の最初の 1 トークンは必ずモデルに出させる (トークンの切れ目のずれを避ける)
llama-server を --port 8099 で起動してから実行する。
"""
import json, os, re, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "exp4"))
import stack as S
B = S.B
THINK = "<think>\n\n</think>\n\n"
FIRST_FREE = False

def lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'

def spans(q):
    w = q.split()
    out = set()
    for i in range(len(w)):
        for j in range(i + 1, len(w) + 1):
            s = " ".join(w[i:j]).strip(",:?.!")
            s = re.sub(r"[,:?!]+$", "", s)
            if s and '"' not in s:
                out.add(s)
    return sorted(out)

class Stat:
    def __init__(self): self.calls = 0; self.forced = 0; self.prefill_ms = 0; self.decode_ms = 0

def choose(prompt, done, cands, st):
    """done (書き終えた部分) の続きを cands の中から 1 つ選ばせる。cands は互いに他の接頭辞にならない (閉じ記号つき)。"""
    cur = ""
    first = True
    while True:
        rem = [c for c in cands if c.startswith(cur)]
        if not rem:
            raise RuntimeError("no candidate for %r" % cur)
        lcp = os.path.commonprefix(rem)
        # 選択の最初の 1 トークンはモデルに出させる。開き引用符だけを先に書き足すと、
        # モデルが学習したトークンの切れ目 (例: '"/' が 1 トークン) とずれて選び方が変わるため
        if len(lcp) > len(cur) and not (first and FIRST_FREE):
            st.forced += len(lcp) - len(cur)
            cur = lcp
        if len(rem) == 1 and not (first and FIRST_FREE):
            return done + cur
        first = False
        if len(rem) == 1:
            continue
        g = "root ::= " + " | ".join(lit(c[len(cur):]) for c in rem)
        r = S.post("/completion", {"prompt": prompt + done + cur, "n_predict": 1, "cache_prompt": True, "id_slot": 0,
                                   "temperature": 0, "grammar": g})
        st.calls += 1; st.prefill_ms += r["timings"]["prompt_ms"]; st.decode_ms += r["timings"]["predicted_ms"]
        if not r["content"]:
            raise RuntimeError("empty token")
        cur += r["content"]


_tok = {}
def toks(text):
    if text not in _tok:
        _tok[text] = S.post("/tokenize", {"content": text})["tokens"]
    return _tok[text]
_detok = {}
def detok(ts):
    k = tuple(ts)
    if k not in _detok:
        _detok[k] = S.post("/detokenize", {"tokens": list(ts)})["content"]
    return _detok[k]

def choose_tok(prompt, done, cands, st):
    """トークンの切れ目を守る版。書き足すのは、残りの候補すべてで同じになる「まるごとのトークン」だけ。
    候補が分かれる所では、モデルに 1 トークン出させる。"""
    cur = ""
    while True:
        rem = [c for c in cands if c.startswith(cur)]
        if not rem:
            raise RuntimeError("no candidate for %r" % cur)
        if len(rem) == 1 and rem[0] == cur:
            return done + cur
        ts = [toks(c[len(cur):]) for c in rem if c != cur]
        common = []
        if len(ts) == len(rem):  # cur そのものが候補なら、終わるか続けるかはモデルが決める
            for col in zip(*ts):
                if all(x == col[0] for x in col):
                    common.append(col[0])
                else:
                    break
            if len(rem) == 1:
                common = ts[0]
        if common:
            text = detok(common)
            if all(c.startswith(cur + text) for c in rem):
                st.forced += len(text)
                cur += text
                continue
        g = "root ::= " + " | ".join(lit(c[len(cur):]) if c != cur else '""' for c in rem)
        r = S.post("/completion", {"prompt": prompt + done + cur, "n_predict": 1, "cache_prompt": True, "id_slot": 0,
                                   "temperature": 0, "grammar": g})
        st.calls += 1; st.prefill_ms += r["timings"]["prompt_ms"]; st.decode_ms += r["timings"]["predicted_ms"]
        if not r["content"]:
            if cur in rem:
                return done + cur
            raise RuntimeError("empty token")
        cur += r["content"]

def call_jump_tok(p, q, st):
    out = choose_tok(p, "", list(B.names), st)
    name = out.strip()
    cand = [' "%s"' % s for s in spans(q)]  # 区切りの空白は次の引数の頭につける (' "' は 1 トークンになりやすい)
    for key in B.req[name]:
        out = choose_tok(p, out, cand, st)
    return out

def call_jump(p, q, st):
    out = choose(p, "", [n + " " for n in B.names], st)
    name = out.strip()
    cand = ['"%s"' % s for s in spans(q)]
    for k, key in enumerate(B.req[name]):
        last = k == len(B.req[name]) - 1
        out = choose(p, out, [c + ("" if last else " ") for c in cand], st)
    return out

def session(mode):
    S.post("/completion", {"prompt": "x", "n_predict": 1, "cache_prompt": False, "id_slot": 0})
    hist = "<|im_start|>system\n%s<|im_end|>\n" % B.SYS_C2
    pending = ""
    tot = dict(wall_ms=0, ok=0, calls=0, forced=0, prefill_ms=0, decode_ms=0)
    for c in B.cases:
        user = ("Result: %s\n\n" % pending if pending else "") + c["q"]
        p = hist + "<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n%s" % (user, THINK)
        w = time.time()
        if mode == "G":
            r = S.post("/completion", {"prompt": p, "n_predict": 96, "cache_prompt": True, "id_slot": 0,
                                       "temperature": 0, "grammar": B.gram_c2(), "stop": ["<|im_end|>"]})
            out = r["content"]; t = r["timings"]
            tot["calls"] += t["predicted_n"]; tot["prefill_ms"] += t["prompt_ms"]; tot["decode_ms"] += t["predicted_ms"]
        else:
            global FIRST_FREE
            FIRST_FREE = mode == "J2"
            st = Stat()
            out = call_jump_tok(p, c["q"], st) if mode == "J3" else call_jump(p, c["q"], st)
            tot["calls"] += st.calls; tot["forced"] += st.forced; tot["prefill_ms"] += st.prefill_ms; tot["decode_ms"] += st.decode_ms
        tot["wall_ms"] += (time.time() - w) * 1000
        name, args = B.parse_c2(out)
        ok = name == c["tool"] and all(s.lower() in args.lower() for s in c["args"])
        tot["ok"] += int(ok)
        if "-v" in sys.argv and not ok:
            print("   x", c["q"][:50], "->", out)
        hist = p + out + "<|im_end|>\n"
        pending = json.dumps({"ok": True, "tool": name})
    n = len(B.cases)
    o = {k: (v / n if k != "ok" else v) for k, v in tot.items()} | {"mode": mode}
    print("%s ok %2d/%d  model tokens/call %5.1f  forced chars/call %5.1f  prefill %4.0f ms  decode %4.0f ms  wall/call %5.0f ms" % (
        mode, o["ok"], n, o["calls"], o["forced"], o["prefill_ms"], o["decode_ms"], o["wall_ms"]))
    return o

if __name__ == "__main__":
    res = [session(m) for m in (sys.argv[1:] and [a for a in sys.argv[1:] if not a.startswith("-")]) or ("G", "J", "J2", "J3")]
    json.dump(res, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "last_run.json"), "w"), indent=1)
