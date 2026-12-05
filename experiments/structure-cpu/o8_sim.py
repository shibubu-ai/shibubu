#!/usr/bin/env python3
"""順 14 (O8): 要求の種類で GPU の順番を決めたときの、人が待つ要求の待ちと裏の仕事の終わる時間の模擬。

GPU 1 枚、連続まとめ打ち (continuous batching)。1 回の繰り返し = 走っている全員が 1 トークン書く
+ 読む待ちの要求の読みを最大 CHUNK トークン (chunked prefill)。
時間の見積もり (4090 + 27B Q4 の見込み。当日に差し替える):
  書く 1 回: DEC_MS * (1 + DEC_SLOPE * (同時の数 - 1))   メモリ帯域で決まるので同時の数にあまり伸びない
  読む: PRE_MS_PER_TOK * トークン数
同時に持てる数 SLOTS は KV の置き場で決まる (順 4: 27B で長さを混ぜると 9)。
要求の種類:
  human : 人が待つ。到着はポアソン。読む 300〜1500、書く 50〜300
  goal  : 目的の途中の歩。N_AGENTS 本のエージェントが閉じた輪で回る。1 歩終わると道具 (exec) の後に次の要求。
          読む・書く量は AppWorld dev の記録 (Qwen3.5-4B ReAct、1 歩ごと) から引く
  bg    : 裏の仕事 (下調べ、手順の作り直し)。読む 4000、書く 1500〜3000
方式:
  fcfs     : 来た順に空いた枠へ。追い出しなし
  type     : 種類の順 (human > goal > bg) で枠へ。追い出しなし
  type_pre : type に加え、人の要求が来て枠がないとき裏の仕事をトークンの切れ目で止めて枠を譲る
             (止めた仕事の KV は RAM へ下ろす。下ろす・戻す時間は SWAP_MS_PER_GB で足す)
"""
import argparse, heapq, json, os, random, statistics

DEC_MS = 25.0; DEC_SLOPE = 0.04; PRE_MS_PER_TOK = 0.35; CHUNK = 512
KV_KB_PER_TOK = 64; SWAP_MS_PER_GB = 1000 / 20.0   # PCIe 4.0 片方向 約 20GB/s の見込み (K6)


def load_steps(path):
    st = []
    for l in open(path):
        r = json.loads(l)
        new = max(1, r["read_tokens"] - r["cached_tokens"])
        st.append((new, r["read_tokens"], r["written_tokens"], r["exec_ms"]))
    return st


class Req:
    __slots__ = ("kind", "arrive", "pre_left", "dec_left", "ctx", "first", "end", "agent", "swapped")

    def __init__(s, kind, arrive, pre, dec, ctx, agent=None):
        s.kind, s.arrive, s.pre_left, s.dec_left, s.ctx, s.agent = kind, arrive, pre, dec, ctx, agent
        s.first = s.end = None; s.swapped = False


PRI = {"human": 0, "goal": 1, "bg": 2}


def sim(policy, a, steps, seed):
    rng = random.Random(seed)
    t = 0.0; T = a.hours * 3600e3
    events = []  # (time, seq, kind, payload)
    seq = 0
    def push(tm, k, p=None):
        nonlocal seq; heapq.heappush(events, (tm, seq, k, p)); seq += 1
    tt = 0.0
    while tt < T:
        tt += rng.expovariate(1 / (a.human_every * 1e3)); push(tt, "human")
    tt = 0.0
    while tt < T:
        tt += rng.expovariate(1 / (a.bg_every * 1e3)); push(tt, "bg")
    for i in range(a.agents):
        push(rng.uniform(0, 5000), "goal", i)
    waiting = []; running = []; paused = []; done = []
    while t < T:
        while events and events[0][0] <= t:
            tm, _, k, p = heapq.heappop(events)
            if k == "human":
                waiting.append(Req("human", tm, rng.randint(300, 1500), rng.randint(50, 300), 8000))
            elif k == "bg":
                waiting.append(Req("bg", tm, 4000, rng.randint(1500, 3000), 4000))
            else:
                new, ctx, w, ex = rng.choice(steps)
                waiting.append(Req("goal", tm, new, max(1, w), ctx, agent=p))
        # 枠へ入れる
        extra_ms = 0.0
        if policy == "fcfs":
            waiting.sort(key=lambda r: r.arrive)
        else:
            waiting.sort(key=lambda r: (PRI[r.kind], r.arrive))
            paused.sort(key=lambda r: (PRI[r.kind], r.arrive))
        if policy == "type_pre":
            # 止めた仕事は、より上の種類が待っていなければ戻す
            while paused and len(running) < a.slots and not any(PRI[w.kind] < PRI[paused[0].kind] for w in waiting):
                r = paused.pop(0); extra_ms += r.ctx * KV_KB_PER_TOK / 1e6 * SWAP_MS_PER_GB; running.append(r)
        while waiting and len(running) < a.slots:
            running.append(waiting.pop(0))
        if policy == "type_pre":
            while waiting and waiting[0].kind == "human":
                victims = [r for r in running if r.kind == "bg"]
                if not victims:
                    break
                v = max(victims, key=lambda r: r.arrive)
                running.remove(v); paused.append(v)
                extra_ms += v.ctx * KV_KB_PER_TOK / 1e6 * SWAP_MS_PER_GB
                running.append(waiting.pop(0))
        if not running:
            nxt = events[0][0] if events else T
            t = max(t, nxt); continue
        # 1 回の繰り返し
        budget = CHUNK; pre_ms = 0.0
        decoding = [r for r in running if r.pre_left == 0]
        for r in sorted(running, key=lambda r: (PRI[r.kind] if policy != "fcfs" else 0, r.arrive)):
            if r.pre_left > 0 and budget > 0:
                n = min(budget, r.pre_left); r.pre_left -= n; budget -= n; pre_ms += n * PRE_MS_PER_TOK
        dec_ms = DEC_MS * (1 + DEC_SLOPE * (len(decoding) - 1)) if decoding else 0.0
        t += dec_ms + pre_ms + extra_ms
        for r in decoding:
            r.dec_left -= 1; r.ctx += 1
            if r.first is None:
                r.first = t
            if r.dec_left == 0:
                r.end = t; running.remove(r); done.append(r)
                if r.kind == "goal":
                    new, ctx, w, ex = rng.choice(steps)
                    push(t + ex + a.tool_ms, "goal", r.agent)
    res = {}
    for k in ("human", "goal", "bg"):
        rs = [r for r in done if r.kind == k and r.arrive > 600e3]  # 最初の 10 分は温まり
        if not rs:
            continue
        ttft = sorted((r.first - r.arrive) / 1e3 for r in rs)
        e2e = sorted((r.end - r.arrive) / 1e3 for r in rs)
        q = lambda xs, p: xs[min(len(xs) - 1, int(p * len(xs)))]
        res[k] = dict(n=len(rs), ttft_p50=round(q(ttft, .5), 2), ttft_p99=round(q(ttft, .99), 2),
                      e2e_p50=round(q(e2e, .5), 1), e2e_p99=round(q(e2e, .99), 1))
    return res


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--steps", default="/mnt/project-files/agentos/appworld/runs/q35_4b_react_dev.steps.jsonl")
    ap.add_argument("--hours", type=float, default=2); ap.add_argument("--slots", type=int, default=9)
    ap.add_argument("--agents", type=int, default=6); ap.add_argument("--human-every", type=float, default=30)
    ap.add_argument("--bg-every", type=float, default=40); ap.add_argument("--tool-ms", type=float, default=500)
    ap.add_argument("--seeds", type=int, default=5)
    a = ap.parse_args()
    steps = load_steps(a.steps)
    print(f"# 条件: 枠 {a.slots}、エージェント {a.agents}、人 {a.human_every}s ごと、裏 {a.bg_every}s ごと、道具 +{a.tool_ms}ms、{a.hours}h x 種 {a.seeds}、記録 {len(steps)} 歩")
    for pol in ("fcfs", "type", "type_pre"):
        agg = {}
        for s in range(a.seeds):
            for k, v in sim(pol, a, steps, s).items():
                for m, x in v.items():
                    agg.setdefault(k, {}).setdefault(m, []).append(x)
        line = [pol]
        for k in ("human", "goal", "bg"):
            if k in agg:
                v = {m: round(statistics.median(xs), 2) for m, xs in agg[k].items()}
                line.append(f"{k}: 最初の字 p50 {v['ttft_p50']}s p99 {v['ttft_p99']}s / 終わり p50 {v['e2e_p50']}s p99 {v['e2e_p99']}s (n={int(v['n'])})")
        print(" | ".join(line), flush=True)
