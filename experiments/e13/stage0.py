"""E13 段 0: お手本の解 (a) Python と (b) 1 行 1 命令の列、のトークン数の比 (モデルなし)。規則は inbox-spec/runner7.md (2026-12-02 17:10Z)。
  python -I stage0.py <murasaki のパス> <tokenizer.json>   (AppWorld の data がある場所で)
出力は id と数だけ。課題文や解の中身は出さない。"""
import ast, io, json, os, sys, tokenize
from tokenizers import Tokenizer
from appworld import load_task_ids
from appworld.task import Task

def strip_comments(code):
    toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
    return "\n".join(l.rstrip() for l in tokenize.untokenize(toks).splitlines() if l.strip())

def U(n): return ast.unparse(n)

def apicall(v):
    """apis.APP.API(...) の形なら (APP.API, args) を返す"""
    if isinstance(v, ast.Await): v = v.value
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and isinstance(v.func.value, ast.Attribute) \
       and isinstance(v.func.value.value, ast.Name) and v.func.value.value.id == "apis":
        args = [U(a) for a in v.args] + [(k.arg + "=" if k.arg else "**") + U(k.value) for k in v.keywords]
        return v.func.value.attr + "." + v.func.attr, args
    return None

def conv(stmts, out):
    for s in stmts:
        if isinstance(s, ast.Assign):
            tgt = U(s.targets[0]) if len(s.targets) == 1 else ",".join(U(t) for t in s.targets)
            c = apicall(s.value)
            out.append(("call %s %s %s" % (tgt, c[0], " ".join(c[1]))).rstrip() if c else "set %s %s" % (tgt, U(s.value)))
        elif isinstance(s, ast.AugAssign):
            out.append("set %s %s" % (U(s.target), U(ast.BinOp(s.target, s.op, s.value))))
        elif isinstance(s, ast.Expr):
            c = apicall(s.value)
            out.append(("call _ %s %s" % (c[0], " ".join(c[1]))).rstrip() if c else "eval %s" % U(s.value))
        elif isinstance(s, ast.For):
            out.append("for %s in %s" % (U(s.target), U(s.iter))); conv(s.body, out); out.append("end")
        elif isinstance(s, ast.While):
            out.append("while %s" % U(s.test)); conv(s.body, out); out.append("end")
        elif isinstance(s, ast.If):
            out.append("if %s" % U(s.test)); conv(s.body, out)
            o = s.orelse
            while len(o) == 1 and isinstance(o[0], ast.If):
                out.append("elif %s" % U(o[0].test)); conv(o[0].body, out); o = o[0].orelse
            if o: out.append("else"); conv(o, out)
            out.append("end")
        elif isinstance(s, ast.Return):
            out.append("ret %s" % (U(s.value) if s.value else ""))
        elif isinstance(s, (ast.Break, ast.Continue, ast.Pass)):
            out.append(type(s).__name__.lower())
        else:
            out.append("eval %s" % U(s))  # 上の規則に無い文 (try など) は 1 文のまま。数を別に数える
            out[-1] = out[-1].replace("\n", " ")
            conv.other = getattr(conv, "other", 0) + 1

repo, tokp = sys.argv[1], sys.argv[2]
tok = Tokenizer.from_file(tokp); nt = lambda s: len(tok.encode(s).ids)
led = json.load(open(os.path.join(repo, "experiments/approach/results/ledger_oracle147.json")))
dev = load_task_ids("dev")
pick = sorted([t for t in dev if t in led and led[t].get("difficulty") == 1], key=lambda t: (led[t]["api_calls"], t))[:int(os.environ.get("E13_N", "12"))]
print("dev", len(dev), "dev with ledger", sum(t in led for t in dev), "difficulty 1 in dev", sum(1 for t in dev if t in led and led[t].get("difficulty") == 1))
ta = tb = 0; res = []
for t in pick:
    g = Task.load(t, load_ground_truth=True, ground_truth_mode="full").ground_truth
    a = strip_comments(g.compiled_solution_code_body)
    out = []; conv(ast.parse(a).body, out)
    b = "\n".join(out)
    na, nb = nt(a), nt(b)
    ta += na; tb += nb
    res.append(dict(id=t, api=led[t]["api_calls"], lines_a=len(a.splitlines()), lines_b=len(out), tok_a=na, tok_b=nb, ratio=round(nb / na, 3)))
    print(json.dumps(res[-1]))
print(json.dumps(dict(total_a=ta, total_b=tb, ratio=round(tb / ta, 3), other_stmts=getattr(conv, "other", 0))))
json.dump(res, open("stage0_result.json", "w"))
