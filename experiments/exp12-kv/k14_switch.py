"""K14: 1 つのスロットを 2 つの会話 (A、B) で交互に使い、待ちから戻ったときに読み直すトークン数を数える。
  python3 k14_switch.py PORT MODE      MODE = none | engine | os
  none:   保存点なし (llama-server を --cache-ram 0 で立てる)。戻るたびに頭から読み直すはず
  engine: エンジンの決め打ち (--cache-ram の既定、前のプロンプトを RAM に持つ)。エンジンが勝手に戻す
  os:     OS の節目 (道具を待つ点 = 自分が書き終えた点) で /slots/0?action=save し、戻るときに action=restore する
          (llama-server を --cache-ram 0 --slot-save-path DIR で立てる)
会話は 4 往復ずつ、A と B を交互に進める。往復ごとに新しく読んだトークン (prompt_n) と、戻すのにかかった時間を出す。"""
import json, sys, time, urllib.request

URL = "http://127.0.0.1:%s" % sys.argv[1]
MODE = sys.argv[2]


def post(path, body):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=3600).read())


def conv_head(name):
    sysmsg = "<|im_start|>system\nYou are agent %s. Tools: read_file(path). Always call one tool per turn.<|im_end|>\n" % name
    doc = "".join("rule %s-%d: keep the value %d in mind.\n" % (name, i, i * 13) for i in range(120))
    return sysmsg + "<|im_start|>user\n" + doc + "Read /etc/%s/0.conf, then the next file each turn.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % name


convs = {n: conv_head(n) for n in ("A", "B")}
rows = []
for turn in range(4):
    for n in ("A", "B"):
        t0 = time.time(); restore_ms = 0
        if MODE == "os" and turn > 0:
            post("/slots/0?action=restore", {"filename": "conv_%s.bin" % n}); restore_ms = (time.time() - t0) * 1000
        r = post("/completion", {"prompt": convs[n], "n_predict": 24, "temperature": 0, "cache_prompt": True, "stop": ["<|im_end|>"]})
        tm = r["timings"]
        convs[n] += r["content"] + "<|im_end|>\n"  # 書き終えた点 (道具を待つ点)
        save_ms = 0
        if MODE == "os":
            # 書いた分まで読ませてから保存する (次に戻ったとき、書いた分を読み直さないように)
            post("/completion", {"prompt": convs[n], "n_predict": 0, "cache_prompt": True})
            t1 = time.time(); post("/slots/0?action=save", {"filename": "conv_%s.bin" % n}); save_ms = (time.time() - t1) * 1000
        convs[n] += "<|im_start|>user\n<tool_response>\nkey_%s_%d = %d\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % (n, turn, turn * 7)
        rows.append({"turn": turn, "conv": n, "new_read": tm["prompt_n"], "cached": tm.get("cache_n"), "restore_ms": round(restore_ms, 1), "save_ms": round(save_ms, 1)})
        print(json.dumps(rows[-1]), flush=True)
back = [r["new_read"] for r in rows if r["turn"] > 0]
print(json.dumps({"mode": MODE, "first_read": rows[0]["new_read"], "resume_new_read_mean": sum(back) / len(back),
                  "restore_ms_mean": sum(r["restore_ms"] for r in rows if r["turn"] > 0) / len(back)}))
