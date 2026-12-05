import json, sys
for t in sys.argv[1:]:
    qs = {q["q"]: q["a"] for q in json.load(open("q_%s.json" % t))}
    rows = [json.loads(l) for l in open("run_%s.jsonl" % t, errors="replace")]
    for m in ("text", "kv", "none"):
        if not any(x["mode"] == m for x in rows): continue
        r = [x for x in rows if x["mode"] == m]
        ok = sum(qs[x["q"]].lower() in x["answer"].lower() for x in r)
        ins = sum(x["insert_ms"] for x in r) / len(r); suf = sum(x["suffix_ms"] for x in r) / len(r); gen = sum(x["gen_ms"] for x in r) / len(r)
        print("%-5s %-4s doc %4d tok  ok %2d/%d  insert %6.1f ms  question %5.1f ms  answer %5.1f ms  total-to-answer %6.1f ms" % (
            t, m, r[0]["doc_tok"], ok, len(r), ins, suf, gen, ins + suf + gen))
