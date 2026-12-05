# SPEC M13 の見積もり: AppWorld の記録 (AppWorld が残す environment_io.md) で、モデルが書いたコードを、
# それまでの文脈 (公式の指示文 + 前の往復のコードと出力) からの n-gram の下書き (prompt lookup) でどれだけ当てられるかを数え、
# union.py の和集合の倍率と合わせて、1 トークンあたりに読む専門家の量 (下書きなし = 1) を出す。用事の文面は文脈に入れていない (控えめ側)。
# 使い方: draft_accept.py TOKENIZE_BIN MODEL INSTRUCTIONS.txt task_dir1 [task_dir2 ...]
import sys, re, subprocess, json, os
tok_bin, model, instr = sys.argv[1:4]
UNION = {1: 1.0, 2: 1.58, 3: 2.06, 4: 2.45, 5: 2.82, 6: 3.12, 7: 3.42, 8: 3.71, 9: 3.98}  # union.py (agentlong、6 と 7 と 9 は補間・外挿)
def tok(s):
    p = '/tmp/_tok.txt'; open(p, 'w').write(s)
    out = subprocess.run([tok_bin, '-m', model, '-f', p, '--ids', '--log-disable', '--no-bos'], capture_output=True, text=True).stdout.strip().splitlines()[-1]
    return json.loads(out)
def simulate(ctx, out, n, D):
    seq = list(ctx); steps = 0; i = 0; reads = 0.0; acc_hist = []
    while i < len(out):
        draft = []
        if len(seq) >= n:
            key = tuple(seq[-n:])
            for j in range(len(seq) - n - 1, -1, -1):  # most recent earlier match
                if tuple(seq[j:j + n]) == key: draft = seq[j + n:j + n + D]; break
        a = 0
        while a < len(draft) and i + a < len(out) and draft[a] == out[i + a]: a += 1
        produced = min(a + 1, len(out) - i)
        reads += UNION[len(draft) + 1]; steps += 1; acc_hist.append(a)
        seq += out[i:i + produced]; i += produced
    return steps, reads
base_ctx = tok(open(instr).read())
for D in (3, 8):
    for n in (2, 3):
        T = S = R = 0
        for d in sys.argv[4:]:
            md = open(os.path.join(d, 'logs', 'environment_io.md')).read()
            blocks = re.findall(r'```python\n(.*?)```\s*```\n(.*?)```', md, re.S)
            ctx = list(base_ctx)
            for code, output in blocks:
                o = tok(code); s, r = simulate(ctx, o, n, D)
                T += len(o); S += s; R += r
                ctx += o + tok(output)
        print(json.dumps({"draft_max": D, "ngram": n, "tokens": T, "tokens_per_verify": round(T / S, 3), "expert_reads_per_token": round(R / T, 3)}))
