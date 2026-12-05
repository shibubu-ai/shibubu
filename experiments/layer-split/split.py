"""呼び出し 1 回の時間を層に分ける (SPEC 16.1 の「今日の数字」を 4090 で取り直す道具)。

入力:
  - runtime/last_bench.json (runtime/bench.py が書く。v0 の wall_ms、prefill_ms、decode_ms、outside_engine_ms)
  - layers.txt (layers.bt の出力。無ければ eBPF の列は空)
使い方:
  python3 split.py --bench ../../runtime/last_bench.json --ebpf layers.txt --calls 20
  --calls は eBPF を取っている間に回した呼び出しの数 (bench.py の v0 は 20 問)。
出力: 層ごとの ms / 呼び出し 1 回 と、1 回の時間に対する割合。results.jsonl に 1 行足す。

足し算になる列 (自前のコード、エンジンの読む、エンジンの書く) と、内側を覗く列
(システムコール、ページの出し入れ、入出力、CPU から外れていた時間) は分けて出す。
内側の列はエンジンや自前の時間の中に重なって含まれるので、足しても 1 回の時間にはならない。
"""
import argparse, json, os, re, sys, time

LINE = re.compile(r"^@(\w+)(?:\[(.*?)\])?:\s*(\d+)\s*$")


def parse_ebpf(text):
    out = {}
    for line in text.splitlines():
        m = LINE.match(line.strip())
        if m:
            name, key, val = m.group(1), m.group(2), int(m.group(3))
            out.setdefault(name, {})[key or ""] = val
    return out


def split(bench, ebpf, calls):
    v0 = bench["v0"]
    wall = v0["wall_ms"]
    own = v0.get("outside_engine_ms", wall - v0["prefill_ms"] - v0["decode_ms"])
    rows = [
        ("4 言語とランタイム (自前のコードと通信)", own, True),
        ("5 モデルの計算: 読む", v0["prefill_ms"], True),
        ("5 モデルの計算: 書く", v0["decode_ms"], True),
    ]
    if ebpf and calls:
        g = lambda k: ebpf.get(k, {})
        per = lambda ns: ns / 1e6 / calls
        for comm in sorted(set(g("sys_ns")) | set(g("off_ns"))):
            rows.append(("9 システムコール (%s)" % comm, per(g("sys_ns").get(comm, 0)), False))
            rows.append(("6 CPU から外れていた時間 (%s、GPU 待ちを含む)" % comm, per(g("off_ns").get(comm, 0)), False))
        for comm, n in sorted(g("pf_n").items()):
            rows.append(("7 ページの失敗の回数 (%s)、回 / 呼び出し" % comm, n / calls, None))
        for comm, n in sorted(g("majpf_n").items()):
            rows.append(("7 大きいページの失敗 (ディスクから) の回数 (%s)、回 / 呼び出し" % comm, n / calls, None))
        bio = g("bio_ns").get("", 0)
        rows.append(("8 入出力 (ブロック装置、機械全体)", per(bio), False))
        rows.append(("8 入出力の量、KB / 呼び出し", g("bio_bytes").get("", 0) / 1024 / calls, None))
    return wall, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", required=True)
    ap.add_argument("--ebpf")
    ap.add_argument("--calls", type=int, default=0)
    ap.add_argument("--note", default="")
    a = ap.parse_args()
    bench = json.load(open(a.bench))
    ebpf = parse_ebpf(open(a.ebpf).read()) if a.ebpf and os.path.exists(a.ebpf) else {}
    wall, rows = split(bench, ebpf, a.calls)
    print("呼び出し 1 回: %.1f ms" % wall)
    print("%-60s %10s %8s" % ("層", "値", "割合"))
    for name, v, additive in rows:
        if additive is None:
            print("%-60s %10.1f %8s" % (name, v, ""))
        else:
            print("%-60s %8.2fms %7.2f%%%s" % (name, v, 100 * v / wall, "" if additive else " (内側)"))
    rec = {"t": time.strftime("%Y-%m-%dT%H:%M:%S"), "note": a.note, "wall_ms": wall,
           "rows": [{"layer": n, "value": round(v, 3), "additive": ad} for n, v, ad in rows]}
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.jsonl"), "a") as f:
        f.write(json.dumps(rec, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    main()
