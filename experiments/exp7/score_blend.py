import json, sys
# usage: score_blend.py pair0 pair1  (reads q_<t>.json, run_blend_<t>.jsonl and run_blend2_<t>.jsonl)
for t in sys.argv[1:]:
    qs = {q["q"]: q["a"] for q in json.load(open("q_%s.json" % t))}
    import os
    rows = [json.loads(l) for f in ("run_blend_%s.jsonl" % t, "run_blend2_%s.jsonl" % t) if os.path.exists(f)
            for l in open(f, errors="replace")]
    modes = list(dict.fromkeys(x["mode"] for x in rows))
    for m in modes:
        r = [x for x in rows if x["mode"] == m]
        ok = sum(qs[x["q"]].lower() in x["answer"].lower() for x in r)
        ins = sum(x["insert_ms"] for x in r) / len(r)
        print("%-5s %-10s recomputed %4d  ok %2d/%d  insert %6.1f ms" % (t, m, r[0]["recomputed"], ok, len(r), ins))
