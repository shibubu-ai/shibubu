"""R3b: 道具が動き始めた時点から、流れてきた出力を順に読み込む (会話の後ろに足していく) と、
道具が終わってから最初のトークンまでの時間がどれだけ縮むか。正しさは、全部そろってから読んだ場合と同じ答えか、で見る。
llama-server を立てておく (--parallel 1)。   python3 r3_stream.py PORT [n_problems]

道具の出力: 計測 12 の自前課題の文書 (2〜6 個、約 900 トークン) を、道具の時間 T 秒で等間隔に K 回に分けて流す。
  wait:   T 秒待って、全部を読んでから質問を読む (今のやり方)
  stream: 1 かたまり届くたびに読んでおく (n_predict=0、cache_prompt)。終わったら最後のかたまりと質問だけ読む
道具の時間 T は、手元で待つ代わりに「届いた時刻」を計算で置く。読むのが届くより遅ければ、読み終わりは届く時刻より後ろにずれる。"""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:%s" % sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 20
K = 8


def post(b):
    r = urllib.request.Request(URL + "/completion", data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r).read())


def read(prompt):  # 読むだけ。かかった時間 (ms)
    t = time.time(); post({"prompt": prompt, "n_predict": 0, "cache_prompt": True}); return (time.time() - t) * 1000


def answer(prompt):
    t = time.time(); r = post({"prompt": prompt, "n_predict": 1, "cache_prompt": True, "temperature": 0})
    ttft = (time.time() - t) * 1000
    full = post({"prompt": prompt, "n_predict": 24, "cache_prompt": True, "temperature": 0, "stop": ["\n", "<|im_end|>"]})
    return ttft, full["content"], r["timings"]["prompt_n"]


rows = [json.loads(l) for l in open(__file__.replace("r3_stream.py", "tasks.jsonl"))]
rows = [r for r in rows if r["split"] == "dev" and r["kind"] == "extract"][:N]
print("| 道具の時間 T | やり方 | 道具が終わってから最初のトークンまで (中央値) | 全部そろってから読んだ場合と同じ答え |")
print("|---|---|---|---|")
for T in (0.0, 1.0, 3.0, 10.0):
    res = {"wait": [], "stream": []}; same = 0
    for r in rows:
        out = "".join(r["docs"]); cut = [len(out) * (i + 1) // K for i in range(K)]
        # wait
        post({"prompt": "x", "n_predict": 0, "cache_prompt": False})
        read(r["head"])
        tt, a_wait, _ = answer(r["head"] + out + r["tail"])
        res["wait"].append(tt)
        # stream: かたまり i は T*(i+1)/K 秒に届く。読み終わり時刻を進めていく
        post({"prompt": "x", "n_predict": 0, "cache_prompt": False})
        read(r["head"])
        clock = 0.0
        for i in range(K - 1):
            arrive = T * 1000 * (i + 1) / K
            clock = max(clock, arrive) + read(r["head"] + out[:cut[i]])
        tt, a_stream, _ = answer(r["head"] + out + r["tail"])
        clock = max(clock, T * 1000) + tt
        res["stream"].append(clock - T * 1000)
        same += a_wait.strip() == a_stream.strip()
    med = lambda x: sorted(x)[len(x) // 2]
    print("| %.0f 秒 | wait | %.0f ms | |" % (T, med(res["wait"])))
    print("| %.0f 秒 | stream | %.0f ms | %d/%d |" % (T, med(res["stream"]), same, len(rows)))
