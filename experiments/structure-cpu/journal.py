#!/usr/bin/env python3
"""順 6 (A5): 仕事のジャーナルの追記と fsync の時間、わざと落としてからの戻りと二重呼び出しの数。

  python3 journal.py lat   [--dir D] [--n 2000]   追記 1 回の時間 (同期なし / fdatasync / fsync / O_DSYNC / まとめて同期)
  python3 journal.py crash [--dir D] [--kills 200] 子を kill -9 で落として戻す。道具の呼び直しの方式ごとに二重呼び出しを数える
  python3 journal.py recover [--dir D]              ジャーナルの長さごとの読み直しの時間

ジャーナルは 1 行 1 記録 (JSON + CRC32)。最後の行が途中で切れていたら捨てる。
「外の世界」は別のファイル (effects) で、道具が実行されると 1 行増える。外の世界は取り消せないので、
二重呼び出し = effects に同じ (仕事, 歩) が 2 回以上出た数。
"""
import argparse, json, os, random, signal, statistics, subprocess, sys, time, zlib

REC = {"t": 0.0, "task": "appworld_50e1ac9_1", "step": 0, "kind": "tool_result",
       "from": "running", "to": "waiting_tool", "reason": 3,
       "payload": "x" * 120}


def line(rec):
    b = json.dumps(rec, separators=(",", ":")).encode()
    return b"%08x " % zlib.crc32(b) + b + b"\n"


def parse(path):
    """正しい行だけ返す。途中で切れた行・CRC の合わない行は数える。"""
    good, torn = [], 0
    try:
        data = open(path, "rb").read()
    except FileNotFoundError:
        return good, torn
    for raw in data.split(b"\n"):
        if not raw:
            continue
        try:
            crc, body = raw.split(b" ", 1)
            if int(crc, 16) != zlib.crc32(body):
                torn += 1; continue
            good.append(json.loads(body))
        except Exception:
            torn += 1
    return good, torn


def pct(xs, p):
    xs = sorted(xs); return xs[min(len(xs) - 1, int(p / 100 * len(xs)))]


def lat(a):
    os.makedirs(a.dir, exist_ok=True)
    res = {}
    for mode in ["none", "fdatasync", "fsync", "O_DSYNC", "group8"]:
        p = os.path.join(a.dir, f"lat_{mode}.log")
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_TRUNC
        if mode == "O_DSYNC":
            flags |= os.O_DSYNC
        fd = os.open(p, flags, 0o644)
        ts = []
        for i in range(a.n):
            r = dict(REC, t=time.time(), step=i)
            t0 = time.perf_counter_ns()
            os.write(fd, line(r))
            if mode == "fdatasync":
                os.fdatasync(fd)
            elif mode == "fsync":
                os.fsync(fd)
            elif mode == "group8" and i % 8 == 7:
                os.fdatasync(fd)
            ts.append((time.perf_counter_ns() - t0) / 1000)
        os.close(fd)
        res[mode] = dict(p50=round(pct(ts, 50), 1), p99=round(pct(ts, 99), 1),
                         p999=round(pct(ts, 99.9), 1), max=round(max(ts), 1),
                         mean=round(statistics.mean(ts), 1))
        print(f"{mode:10s} µs  p50 {res[mode]['p50']:8.1f}  p99 {res[mode]['p99']:8.1f}  p99.9 {res[mode]['p999']:8.1f}  max {res[mode]['max']:8.1f}  mean {res[mode]['mean']:8.1f}", flush=True)
    json.dump(res, open(os.path.join(a.dir, "lat.json"), "w"), indent=1)


# ---- 落とす試験 ----
STEPS = 30


def worker(a):
    """1 つの仕事を STEPS 歩進める。各歩: 呼ぶ意図を書く → 道具 (外の世界に 1 行) → 結果を書く → 考える。"""
    jp = os.path.join(a.dir, "journal.log"); ep = os.path.join(a.dir, "effects.log")
    t_start = time.perf_counter()
    recs, torn = parse(jp)
    done = {r["step"] for r in recs if r["kind"] == "result"}
    intent = {r["step"] for r in recs if r["kind"] == "intent"}
    jfd = os.open(jp, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    efd = os.open(ep, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
    if torn:  # 切れた行のあとに書き足すと次の読みで混ざるので、改行で区切る
        os.write(jfd, b"\n")

    def jw(r):
        os.write(jfd, line(r)); os.fdatasync(jfd)

    def tool(step):
        time.sleep(random.uniform(0, 0.004))           # 道具の時間
        os.write(efd, b"%d\n" % step); os.fdatasync(efd)
        time.sleep(random.uniform(0, 0.002))           # 返事が戻るまで

    t_ready = time.perf_counter()
    print(json.dumps({"recover_ms": (t_ready - t_start) * 1000, "records": len(recs), "torn": torn}), flush=True)
    for s in range(STEPS):
        if s in done:
            continue
        if s in intent:  # 意図はあるが結果がない = 道具が走ったか分からない
            if a.policy == "blind":
                pass                                   # そのまま呼び直す
            elif a.policy == "key":                    # 外の世界に冪等の鍵で問い合わせる (Stripe などの Idempotency-Key 型)
                eff = open(ep, "rb").read().split()
                if b"%d" % s in eff:
                    jw({"kind": "result", "step": s, "recovered": True}); continue
            elif a.policy == "ask":                    # 分からない物は人に聞く印をつけて飛ばす (A4 の印)
                jw({"kind": "result", "step": s, "unknown": True}); continue
        jw({"kind": "intent", "step": s})
        tool(s)
        jw({"kind": "result", "step": s})
        time.sleep(random.uniform(0.001, 0.003))       # 考える (モデル)
    jw({"kind": "done"})
    os.close(jfd); os.close(efd)


def crash(a):
    out = {}
    for policy in ["blind", "key", "ask"]:
        rng = random.Random(1)
        d = os.path.join(a.dir, f"crash_{policy}")
        os.makedirs(d, exist_ok=True)
        tot = dict(kills=0, doubles=0, unknown=0, torn=0, runs=0, recover_ms=[])
        for run in range(a.runs):
            for f in ("journal.log", "effects.log"):
                try: os.remove(os.path.join(d, f))
                except FileNotFoundError: pass
            kills_this = 0
            while True:
                p = subprocess.Popen([sys.executable, __file__, "_worker", "--dir", d, "--policy", policy],
                                     stdout=subprocess.PIPE, text=True)
                first = p.stdout.readline()
                if first:
                    info = json.loads(first); tot["recover_ms"].append(info["recover_ms"]); tot["torn"] += info["torn"]
                if kills_this < a.kills_per_run:
                    time.sleep(rng.uniform(0.0, 0.05))
                    if p.poll() is None:
                        p.send_signal(signal.SIGKILL); p.wait(); kills_this += 1; tot["kills"] += 1
                        continue
                p.wait()
                recs, _ = parse(os.path.join(d, "journal.log"))
                if any(r["kind"] == "done" for r in recs):
                    break
            eff = open(os.path.join(d, "effects.log")).read().split()
            from collections import Counter
            c = Counter(eff)
            tot["doubles"] += sum(v - 1 for v in c.values() if v > 1)
            missing = STEPS - len(c)
            recs, _ = parse(os.path.join(d, "journal.log"))
            tot["unknown"] += sum(1 for r in recs if r.get("unknown"))
            tot["runs"] += 1
            tot.setdefault("missing", 0); tot["missing"] += missing
        rm = tot.pop("recover_ms")
        tot["recover_ms_p50"] = round(pct(rm, 50), 1); tot["recover_ms_p99"] = round(pct(rm, 99), 1)
        out[policy] = tot
        print(policy, json.dumps(tot), flush=True)
    json.dump(out, open(os.path.join(a.dir, "crash.json"), "w"), indent=1)


def recover(a):
    os.makedirs(a.dir, exist_ok=True)
    p = os.path.join(a.dir, "big.log")
    res = []
    for n in (1_000, 10_000, 100_000, 1_000_000):
        with open(p, "wb") as f:
            for i in range(n):
                f.write(line(dict(REC, step=i)))
        os.system(f"sync; echo 3 > /proc/sys/vm/drop_caches 2>/dev/null")
        t0 = time.perf_counter(); recs, torn = parse(p); t1 = time.perf_counter()
        res.append(dict(records=n, MB=round(os.path.getsize(p) / 1e6, 1), parse_ms=round((t1 - t0) * 1000, 1)))
        print(res[-1], flush=True)
    os.remove(p)
    json.dump(res, open(os.path.join(a.dir, "recover.json"), "w"), indent=1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd"); ap.add_argument("--dir", default="/home/user/jtest")
    ap.add_argument("--n", type=int, default=2000); ap.add_argument("--runs", type=int, default=40)
    ap.add_argument("--kills-per-run", type=int, default=5); ap.add_argument("--policy", default="blind")
    a = ap.parse_args()
    {"lat": lat, "crash": crash, "recover": recover, "_worker": worker}[a.cmd](a)
