"""記録 (tr/*.topk) を使ってシミュレータを回し、表を作る。すべてシミュレータの値 (実機ではない)。
調整用 (DEV) の会話で設定を決め、評価用 (TEST) の会話の値を表に載せる。
  python3 run_sim.py TRACE_DIR > sim_results.json
"""
import json, subprocess, sys, os, itertools
import numpy as np
D = sys.argv[1]; SIM = os.environ.get('MOE_SIM', '/home/user/work/moe_sim')
DEV = ['s_agent1', 'agentlong_dev', 's_code1', 'ja_spec', 'py_code', 'en_prose']
TEST = ['s_agent2', 'agentlong_test', 'tool_json', 's_code2', 'c_code', 's_ja', 'ja_open']
L, K, E = 48, 8, 128
def p(n): return f'{D}/{n}.topk'
def sim(args, tests):
    out = subprocess.run([SIM, '--E', str(E), '--L', str(L), '--k', str(K)] + args + [p(t) for t in tests], capture_output=True, text=True, check=True).stdout
    return json.loads(out)
def agg(r):
    s = r['sessions']; T = sum(x['tokens'] for x in s)
    w = lambda k: sum(x[k] * x['tokens'] for x in s) / T
    ms = sum(x['tokens'] / x['tok_s'] for x in s)
    return {k: round(w(k), 4) for k in ('vram_hit', 'ram_hit', 'ssd', 'ssd_mb_per_tok')} | {'tok_s': round(T / ms, 2), 'tok_s_first256': round(np.mean([x['tok_s_first256'] for x in s]), 2), 'per_session_tok_s': [x['tok_s'] for x in s]}
calib = ','.join(p(n) for n in DEV)
res = {'note': 'simulator values, Qwen3-30B-A3B routing traces, cost model of README', 'dev': DEV, 'test': TEST, 'runs': []}
def run(name, args, tests=TEST):
    r = agg(sim(args, tests)); r['name'] = name; r['args'] = args; res['runs'].append(r); print(name, r, file=sys.stderr, flush=True); return r
# 記憶の割合: Qwen3-Next-80B-A3B Q4 (専門家 約 46GB) を VRAM 24GB (専門家に約 18GB) + RAM 32GB (専門家に約 22GB) に置く場合 = VRAM 0.39、RAM 0.48
# 小さい機械 (同じ 80B を VRAM 8GB + RAM 16GB 程度に置く、または 3 倍大きいモデルを今の機械に置くのに近い割合) = VRAM 0.14、RAM 0.18
for tag, fv, fr in (('80B/24G+32G', 0.39, 0.48), ('80B/少メモリ', 0.14, 0.18)):
    base = ['--vram', str(fv), '--ram', str(fr)]
    run(f'{tag} A Strata (固定の上位を VRAM、外れは CPU)', base + ['--policy', 'static', '--calib', calib, '--miss', 'cpu', '--ram-policy', 'lru'])
    run(f'{tag} B SGLang (VRAM は LRU、RAM なし、SSD から GPU)', ['--vram', str(fv), '--ram', '0', '--policy', 'lru', '--miss', 'gpu'])
    run(f'{tag} llama.cpp moe-cache 型 (CRF、外れは GPU へ)', base + ['--policy', 'crf', '--miss', 'gpu'])
    run(f'{tag} C 混成 LRU', base + ['--policy', 'lru', '--miss', 'smart'])
    run(f'{tag} C 混成 CRF', base + ['--policy', 'crf', '--miss', 'smart'])
    run(f'{tag} C 混成 起動時に表で埋める+CRF', base + ['--policy', 'static+crf', '--calib', calib, '--miss', 'smart'])
    for pf in ('prev', 'pred .pred_trans', 'pred .pred_gate'):
        run(f'{tag} C CRF + 先読み {pf}', base + ['--policy', 'crf', '--miss', 'smart', '--prefetch'] + pf.split())
    run(f'{tag} C CRF 再起動で使われ方を引き継ぐ', base + ['--policy', 'crf', '--miss', 'smart', '--warm', '1'])
    run(f'{tag} C CRF 再起動で引き継ぐ + 先読み gate', base + ['--policy', 'crf', '--miss', 'smart', '--warm', '1', '--prefetch', 'pred', '.pred_gate'])
json.dump(res, sys.stdout, ensure_ascii=False, indent=1)
