"""E13 段 2: 変換器の確かめ (モデルなし)。お手本の解 (train+dev 全部) を Python→ISA 風→Python と通し、構文木が同じか数える。
  python -I roundtrip.py   (AppWorld の data がある場所で、APPWORLD_ROOT を指して)。出力は件数と id だけ。"""
import ast, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isa import py_to_isa, isa_to_py, strip_comments
from appworld import load_task_ids
from appworld.task import Task
ids = load_task_ids("train") + load_task_ids("dev")
ok = bad = 0; bads = []
for t in ids:
    g = Task.load(t, load_ground_truth=True, ground_truth_mode="full").ground_truth
    orig = strip_comments(g.compiled_solution_code_body)
    try:
        isa = py_to_isa(orig, imports=os.environ.get("E13_IMPORTS") == "1"); back = isa_to_py(isa)
        class A(ast.NodeTransformer):
            def visit_AugAssign(self, n):
                self.generic_visit(n)
                import copy; t = copy.deepcopy(n.target); t.ctx = ast.Load()
                return ast.copy_location(ast.Assign(targets=[n.target], value=ast.BinOp(t, n.op, n.value)), n)
        norm = lambda c: ast.dump(ast.fix_missing_locations(A().visit(ast.parse(c))))
        same = norm(back) == norm(orig)
        again = py_to_isa(back, imports=os.environ.get("E13_IMPORTS") == "1") == isa
    except Exception as e:
        same = again = False; bads.append((t, type(e).__name__, str(e)[:60]))
    if same and again: ok += 1
    else:
        bad += 1
        if not bads or bads[-1][0] != t: bads.append((t, "diff", ""))
print(json.dumps(dict(tasks=len(ids), roundtrip_ok=ok, bad=bad, bad_ids=[b[0] for b in bads][:20], kinds=sorted({b[1] + ":" + b[2] for b in bads})[:10])))
