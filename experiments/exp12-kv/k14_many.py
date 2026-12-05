"""K14 の残り (spec 2 の頼み、2026-12-01): 会話の数が --cache-ram の枠を超えるときと、プロセスをまたぐとき。
  python3 k14_many.py PORT MODE N_CONV ROUNDS [RESTART_AFTER_ROUND]
  MODE = engine (エンジンの決め打ち、--cache-ram を 2〜3 会話分に絞って立てる) | os (書き終えた点で /slots save、戻るとき restore。--cache-ram 0)
  RESTART_AFTER_ROUND を付けると、その回の後に環境変数 RESTART_CMD を実行する (サーバを落として立て直す)。
会話 N 個を 1 往復ずつ回り持ちで進める。戻ったときに新しく読んだトークン (prompt_n) と時間を出す。"""
import json, os, subprocess, sys, time, urllib.request

URL = "http://127.0.0.1:%s" % sys.argv[1]
MODE, N, ROUNDS = sys.argv[2], int(sys.argv[3]), int(sys.argv[4])
RESTART = int(sys.argv[5]) if len(sys.argv) > 5 else -1


def post(path, body):
    r = urllib.request.Request(URL + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=3600).read())


def conv_head(name):
    sysmsg = "<|im_start|>system\nYou are agent %s. Tools: read_file(path). Always call one tool per turn.<|im_end|>\n" % name
    doc = "".join("rule %s-%d: keep the value %d in mind.\n" % (name, i, i * 13) for i in range(120))
    return sysmsg + "<|im_start|>user\n" + doc + "Read /etc/%s/0.conf, then the next file each turn.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % name


names = ["C%d" % i for i in range(N)]
convs = {n: conv_head(n) for n in names}
rows = []
for rnd in range(ROUNDS):
    for n in names:
        t0 = time.time(); restore_ms = 0
        if MODE == "os" and rnd > 0:
            post("/slots/0?action=restore", {"filename": "k14m_%s.bin" % n}); restore_ms = (time.time() - t0) * 1000
        r = post("/completion", {"prompt": convs[n], "n_predict": 24, "temperature": 0, "cache_prompt": True, "stop": ["<|im_end|>"]})
        tm = r["timings"]
        convs[n] += r["content"] + "<|im_end|>\n"
        if MODE == "os":
            post("/completion", {"prompt": convs[n], "n_predict": 0, "cache_prompt": True})
            post("/slots/0?action=save", {"filename": "k14m_%s.bin" % n})
        convs[n] += "<|im_start|>user\n<tool_response>\nkey_%s_%d = %d\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % (n, rnd, rnd * 7)
        rows.append({"round": rnd, "conv": n, "new_read": tm["prompt_n"], "cached": tm.get("cache_n"), "restore_ms": round(restore_ms, 1),
                     "read_ms": round(tm["prompt_ms"]), "total_ms": round((time.time() - t0) * 1000)})
        print(json.dumps(rows[-1]), flush=True)
    if rnd == RESTART:
        subprocess.run(os.environ["RESTART_CMD"], shell=True, check=True)
        print(json.dumps({"restart_after_round": rnd}), flush=True)
back = [r for r in rows if r["round"] > 0]
aft = [r for r in rows if r["round"] == RESTART + 1] if RESTART >= 0 else []
m = lambda xs, k: round(sum(x[k] for x in xs) / max(1, len(xs)), 1)
print(json.dumps({"mode": MODE, "n_conv": N, "first_read": m([r for r in rows if r["round"] == 0], "new_read"),
                  "resume_new_read_mean": m(back, "new_read"), "resume_total_ms_mean": m(back, "total_ms"),
                  "after_restart_new_read_mean": m(aft, "new_read") if aft else None, "restore_ms_mean": m(back, "restore_ms")}))
