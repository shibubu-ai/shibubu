"""N2 (SPEC 13.6c): llama-server の slot save/restore で、線形層と注意の層の状態の大きさと、保存・復元の秒を測る。
文脈は murasaki のソースの断片 (課題文は使わない)。使い方:
  llama-server -m Qwen3.5-4B-Q4_K_M.gguf -t 4 -c 32768 --parallel 1 --cache-ram 1024 --jinja --reasoning off --port 8120 --slot-save-path $SAVE
  python3 slot_state.py --port 8120 --save-dir $SAVE --repo <murasaki> [--sizes 2048,8192,16384] [--match 10] [--match-tokens 2048]
数だけ出す (本文は出さない)。"""
import argparse, glob, json, os, time, urllib.request

def post(port, path, body, timeout=7200):
    req = urllib.request.Request("http://127.0.0.1:%d%s" % (port, path), data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(req, timeout=timeout).read())

def source_tokens(port, repo):
    text = ""
    for f in sorted(glob.glob(os.path.join(repo, "**", "*.py"), recursive=True)):
        if os.path.getsize(f) > 2000:
            text += open(f, errors="ignore").read() + "\n"
        if len(text) > 400000:
            break
    return post(port, "/tokenize", {"content": text})["tokens"]

def detok(port, toks):
    return post(port, "/detokenize", {"tokens": toks})["content"]

def gen(port, prompt, cache):
    t = time.time()
    r = post(port, "/completion", {"prompt": prompt, "n_predict": 64, "temperature": 0, "seed": 1, "cache_prompt": cache, "id_slot": 0})
    return r["content"], time.time() - t, r.get("timings", {})

def slot(port, action, name):
    t = time.time(); post(port, "/slots/0?action=" + action, {"filename": name} if name else {}); return time.time() - t

ap = argparse.ArgumentParser()
ap.add_argument("--port", type=int, default=8120); ap.add_argument("--save-dir", required=True); ap.add_argument("--repo", required=True)
ap.add_argument("--sizes", default="2048,8192,16384"); ap.add_argument("--match", type=int, default=10); ap.add_argument("--match-tokens", type=int, default=2048)
a = ap.parse_args()
toks = source_tokens(a.port, a.repo)
print("tokens available", len(toks))
for n in [int(x) for x in a.sizes.split(",") if x]:
    prompt = detok(a.port, toks[:n]) + "\n# Summarize the above in one sentence:"
    slot(a.port, "erase", None)
    out, t_read, tm = gen(a.port, prompt, False)          # 読み直す秒 (使い回しなし) と、ふつうに読んだ後の状態
    ts = slot(a.port, "save", "n2_%d.bin" % n)
    size = os.path.getsize(os.path.join(a.save_dir, "n2_%d.bin" % n)) / 1e6
    slot(a.port, "erase", None)
    tr = slot(a.port, "restore", "n2_%d.bin" % n)
    out2, t_after, tm2 = gen(a.port, prompt, True)
    print(json.dumps(dict(ctx=n, prompt_tokens=tm.get("prompt_n"), save_mb=round(size, 1), save_s=round(ts, 2), restore_s=round(tr, 2),
                          reread_s=round(tm.get("prompt_ms", 0) / 1000, 2), after_restore_prompt_n=tm2.get("prompt_n"), after_restore_s=round(t_after, 2), same_output=out == out2)), flush=True)
    os.remove(os.path.join(a.save_dir, "n2_%d.bin" % n))
ok = 0
for i in range(a.match):
    lo = (i * 3001) % max(1, len(toks) - a.match_tokens)
    prompt = detok(a.port, toks[lo:lo + a.match_tokens]) + "\n# Continue the code:"
    slot(a.port, "erase", None)
    base, _, _ = gen(a.port, prompt, False)
    slot(a.port, "save", "n2_m.bin"); slot(a.port, "erase", None); slot(a.port, "restore", "n2_m.bin")
    got, _, tm = gen(a.port, prompt, True)
    ok += base == got
    print(json.dumps(dict(i=i, same=base == got, reprocessed_tokens=tm.get("prompt_n"))), flush=True)
os.remove(os.path.join(a.save_dir, "n2_m.bin"))
print("一致 %d/%d" % (ok, a.match))
