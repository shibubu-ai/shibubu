"""学習データ生成の検査 (モデルも AppWorld も要らない): python3 -m unittest bench.tests.test_datagen (リポジトリの直下から)"""
import contextlib, json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from datagen import convert, holes, leak, solve

SPLITS = {"train": ["aaa_1", "aaa_2", "aaa_3", "bbb_1", "bbb_2", "bbb_3", "ccc_1", "ccc_2", "ccc_3"],
          "dev": ["ddd_1"], "test_normal": ["eee_1", "eee_2"], "test_challenge": ["fff_1"]}


class FakeEnv:
    """スクリプトどおりに返す環境。scripts[task_id] = (各歩のコード→実行結果, 呼ぶ API, 公式の判定, お手本の呼び出し)"""
    def __init__(self, plan): self.plan = plan; self.gt = {}

    @contextlib.contextmanager
    def open(self, tid):
        p = self.plan[tid]; calls = []; st = {"done": False}
        class S:
            messages0 = [{"role": "user", "content": "USER PROMPT " + tid}]
            @staticmethod
            def execute(code):
                if "boom" in code: return "Execution failed. Traceback: boom"
                for c in p["calls"].get(code, []): calls.append(c)
                if "complete_task" in code: st["done"] = True
                return "ok " + code[:10]
            completed = staticmethod(lambda: st["done"])
            evaluate = staticmethod(lambda: {"success": p["success"], "passes": ["a"], "failures": [] if p["success"] else ["b"], "num_tests": 2})
            api_calls = staticmethod(lambda: list(calls))
            gt_api_calls = staticmethod(lambda: p.get("gt"))
        yield S


def model(replies):
    it = iter(replies)
    return lambda messages: {"content": next(it), "usage": {"prompt_tokens": 10, "completion_tokens": 5}}


def code(c): return "```python\n%s\n```" % c


W = {"method": "post", "url": "/venmo/payments", "data": {"amount": 5}}
LOGIN = {"method": "post", "url": "/venmo/auth/token", "data": {"u": 1}}


class T(unittest.TestCase):
    def setUp(self):
        self.gate = leak.Gate(SPLITS, seen={"bbb_2"})

    # --- 混入検査
    def test_gate_passes_train(self):
        self.assertEqual(self.gate.reasons("aaa_1", "train"), [])

    def test_gate_blocks_test_and_dev_ids(self):
        for i in ("eee_1", "ddd_1", "fff_1"):
            self.assertTrue(self.gate.reasons(i, "train"), i)
        self.assertTrue(self.gate.reasons("aaa_1", "test_normal"))  # 分割名が違う

    def test_gate_blocks_seen_and_its_scenario(self):
        self.assertTrue(self.gate.reasons("bbb_2", "train"))
        self.assertIn("同じシナリオ", " ".join(self.gate.reasons("bbb_1", "train")))  # seen の兄弟も落とす

    def test_gate_blocks_sibling_of_test_scenario(self):
        g = leak.Gate({**SPLITS, "train": SPLITS["train"] + ["eee_3"]})  # 同じ話の変形が train 側に紛れた
        self.assertIn("同じシナリオ", " ".join(g.reasons("eee_3", "train")))

    def test_pick_tasks_only_clean(self):
        ids = leak.pick_tasks(self.gate, 20)
        self.assertEqual(sorted(ids), ["aaa_1", "aaa_2", "aaa_3", "ccc_1", "ccc_2", "ccc_3"])
        self.assertEqual(leak.pick_tasks(self.gate, 3)[:3], ["aaa_1", "ccc_1", "aaa_2"])  # シナリオが散る

    def test_real_split_file_is_consistent(self):
        g = leak.load_gate()
        self.assertEqual(len(g.train), 90)
        self.assertFalse({leak.scenario_of(i) for i in g.train} & set(g.forbidden_scenarios), "train と dev/test でシナリオが重なる")

    # --- 穴
    def test_holes_repeat_write(self):
        self.assertTrue(holes.check([LOGIN, W, W], [LOGIN, W], "aaa_1"))
        self.assertEqual(holes.check([LOGIN, LOGIN, W], [LOGIN, W], "aaa_1"), [])  # 認証の繰り返しは書き込みに数えない

    def test_holes_repeat_ignores_token(self):
        a = {**W, "data": {"amount": 5, "access_token": "t1"}}; b = {**W, "data": {"amount": 5, "access_token": "t2"}}
        self.assertIn("repeat_write", " ".join(holes.check([a, b], [a], "aaa_1", lenient=True)))

    def test_holes_count_vs_gt(self):
        W2 = {**W, "data": {"amount": 6}}
        self.assertEqual(holes.check([W, W2], [W, W2], "aaa_1"), [])
        self.assertTrue(holes.check([W, W2], [W], "aaa_1"))  # 件数が増えた
        self.assertEqual(holes.check([W, W2], [W], "aaa_1", lenient=True), [])  # lenient は count を見ない
        self.assertTrue(holes.check([W, W2], [W], "22cc237_1", lenient=True))  # 既知の穴は lenient でも見る
        self.assertTrue(holes.check([W], None, "aaa_1"))  # お手本が取れないときは通さない

    # --- 解く・選ぶ・書き出す
    def run_tasks(self):
        plan = {"aaa_1": {"success": True, "calls": {"c1": [LOGIN, W]}, "gt": [LOGIN, W]},
                "aaa_2": {"success": True, "calls": {"c1": [LOGIN, W, W]}, "gt": [LOGIN, W]},   # 穴: 書き込みの繰り返し
                "aaa_3": {"success": False, "calls": {}, "gt": [LOGIN, W]},
                "ccc_1": {"success": True, "calls": {"c1": [LOGIN, W]}, "gt": [LOGIN, W]}}
        env = FakeEnv(plan); recs = []
        scripts = {"aaa_1": [code("boom"), code("c1"), code("apis.supervisor.complete_task()")],
                   "aaa_2": [code("c1"), code("apis.supervisor.complete_task()")],
                   "aaa_3": [code("c1"), code("apis.supervisor.complete_task()")],
                   "ccc_1": [code("c1"), code("apis.supervisor.complete_task()")]}
        for tid, rep in scripts.items():
            recs.append(solve.solve_task(env, tid, model(rep), "train", 0, source={"model": "fake"}, prompt_sha="p1", gate=self.gate))
        return recs

    def test_solve_marks_and_accept(self):
        r = {x["task_id"]: x for x in self.run_tasks()}
        self.assertEqual(r["aaa_1"]["steps"][0]["marks"], ["exec_error"]); self.assertEqual(r["aaa_1"]["first_error_step"], 1)
        self.assertTrue(solve.accepted(r["aaa_1"]))
        self.assertFalse(solve.accepted(r["aaa_2"])); self.assertTrue(r["aaa_2"]["official"]["success"])  # 公式は通るが穴で落とす
        self.assertFalse(solve.accepted(r["aaa_3"])); self.assertIn("completed_wrong", r["aaa_3"]["steps"][-1]["marks"])
        self.assertIn("wrote_repeat", r["aaa_2"]["steps"][0]["marks"])
        self.assertNotIn("trace", json.dumps(r["aaa_3"]["official"]))  # 失敗の中身 (正解を含む trace) を持たない

    def test_solve_refuses_leaky_task_before_running(self):
        with self.assertRaises(leak.LeakError):
            solve.solve_task(FakeEnv({}), "eee_1", model([]), "train", gate=self.gate)

    def test_export_selects_and_roundtrips(self):
        recs = self.run_tasks()
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, "raw.jsonl")
            with open(raw, "w") as f:
                for x in recs: f.write(json.dumps(x, ensure_ascii=False) + "\n")
            out = os.path.join(d, "sft.jsonl")
            man = convert.export([raw], out, self.gate, "messages", current_prompt_sha="p1")
            self.assertEqual(man["examples"], 2); self.assertEqual(man["dropped"], {"穴の検査": 1, "公式が通さない": 1})
            ex = [json.loads(l) for l in open(out)]
            e = next(x for x in ex if x["meta"]["task_id"] == "aaa_1")
            self.assertEqual(len(e["loss_mask"]), len(e["messages"]))
            self.assertEqual(e["loss_mask"][0], 0)       # prompt は損失なし
            self.assertEqual(e["loss_mask"][1], 0)       # 例外になった歩は文脈に残すが損失なし
            self.assertEqual(e["loss_mask"][3], 1)       # 直した歩は損失あり
            self.assertEqual(e["meta"]["split"], "train"); self.assertEqual(e["meta"]["reward"], 1.0)
            self.assertNotIn("warning", man)
            man = convert.export([raw], out, self.gate, "steps")
            self.assertEqual(man["examples"], 4)  # aaa_1 は誤りの歩を除く 2、ccc_1 は 2
            man = convert.export([raw], out, self.gate, "steps", mask_error_steps=False)
            self.assertEqual(man["examples"], 5)
            man = convert.export([raw], out, self.gate, "messages", current_prompt_sha="p2")
            self.assertIn("warning", man)

    def test_export_drops_leaky_records(self):
        recs = self.run_tasks()
        bad = json.loads(json.dumps(recs[0])); bad["task_id"], bad["scenario"] = "eee_1", "eee"  # わざと test の id を 1 つ混ぜる
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, "raw.jsonl")
            with open(raw, "w") as f:
                for x in recs + [bad]: f.write(json.dumps(x) + "\n")
            man = convert.export([raw], os.path.join(d, "o.jsonl"), self.gate)
            self.assertEqual(man["dropped"]["混入検査"], 1)
            ids = {json.loads(l)["meta"]["task_id"] for l in open(os.path.join(d, "o.jsonl"))}
            self.assertNotIn("eee_1", ids)

    def test_gate_file_catches_bypass(self):
        with tempfile.TemporaryDirectory() as d:
            p = os.path.join(d, "x.jsonl")
            open(p, "w").write(json.dumps({"messages": [], "meta": {"task_id": "eee_1", "split": "train"}}) + "\n")
            with self.assertRaises(leak.LeakError):
                leak.gate_file(p, self.gate)

    def test_custom_format_pluggable(self):
        @convert.fmt("t_only")
        def f(rec, **_): return [{"text": rec["messages"][-1]["content"], "meta": {"task_id": rec["task_id"], "split": rec["split"]}}]
        recs = self.run_tasks()
        with tempfile.TemporaryDirectory() as d:
            raw = os.path.join(d, "r.jsonl")
            open(raw, "w").write("".join(json.dumps(x) + "\n" for x in recs))
            with self.assertRaises(Exception):  # roundtrip は messages/prompt を前提にするので、独自形式は roundtrip を持つ形で足す
                convert.export([raw], os.path.join(d, "o.jsonl"), self.gate, "t_only")
        del convert.FORMATS["t_only"]


if __name__ == "__main__":
    unittest.main()
