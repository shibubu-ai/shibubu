"""計測器のモデルなしの検査: python3 -m unittest bench.tests.test_meter (リポジトリの直下から)"""
import json, os, sys, tempfile, unittest
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from meter import cost as C, precheck as P
from meter.meter import Meter, load
from meter.to_records import meter_rows, legacy_stats
from meter.stats import wilson


class T(unittest.TestCase):
    def test_wilson(self):
        self.assertEqual(wilson(0, 6), (0.0, 39.0))  # SPEC の「0/6 は 0〜39%」と同じ
        self.assertEqual(wilson(0, 0), ("", ""))

    def test_cache_split(self):
        s = C.split_cache([(1000, 100), (1300, 50), (1400, 20)])
        self.assertEqual(s[0][2:], (0, 1000)); self.assertEqual(s[1][2:], (1100, 200)); self.assertEqual(s[2][2:], (1350, 50))
        s = C.split_cache([(1000, 100), (1300, 50)], rewinds={2})  # 巻き戻しで当たり 0
        self.assertEqual(s[1][2], 0)

    def test_cost_cache_cheaper(self):
        tr = C.split_cache([(1000, 100), (1300, 50), (1400, 20)])
        p = C.PRICES["sonnet-4.5"]
        self.assertLess(C.task_usd(tr, p), C.task_usd(tr, p, cache=False))
        self.assertAlmostEqual(C.turn_usd(1000, 0, 0, 0, (1.0, 0)), 0.001)
        self.assertAlmostEqual(C.turn_usd(1000, 0, 1000, 0, (1.0, 0)), 0.0001)

    def test_meter_roundtrip(self):
        with tempfile.TemporaryDirectory() as d:
            m = Meter("t1", "MCPMark (filesystem)", "q", "plain", engine={"ctx": 32768, "threads": 4}, out_dir=d,
                      official={"score": 32.1, "source": "順位表"})
            m.begin("a/x"); m.turn(1000, 100); m.turn(1300, 50); m.turn(900, 20, rewind=True)
            ev = m.end(True, "公式 verify")
            self.assertEqual((ev["turns"], ev["rewinds"], ev["rewind_at"], ev["ctx_max"]), (3, 1, [3], 1300))
            m.begin("a/y"); m.turn(500, 10); m.end(False, "公式 verify", valid=False, invalid_reason="2 時間の上限")
            m.begin("a/z"); m.turn(500, 10); m.end(False, "公式 verify")
            os.makedirs(os.path.join(d, "meter"))
            os.replace(m.path, os.path.join(d, "meter", "t1.jsonl"))
            rows = meter_rows(d)
            ok = [r for r in rows if r["有効"] == "有効"][0]; bad = [r for r in rows if r["有効"] == "無効"][0]
            self.assertEqual((ok["通過"], ok["件数"], ok["往復数(合計)"], ok["巻き戻し(合計)"]), (1, 2, 4, 1))
            self.assertEqual((bad["件数"], bad["無効の理由"]), (1, "2 時間の上限"))
            self.assertIn("32.1%", ok["公式値(参考)"]); self.assertIn("ctx=32768", ok["エンジン・設定"])

    def test_paid_requires_precheck(self):
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaises(SystemExit): Meter("t2", "b", "m", "a", price="sonnet-4.5", out_dir=d)

    def test_diagnose(self):
        from meter.diagnose import diagnose
        with tempfile.TemporaryDirectory() as d:
            def mk(name, arm, passes, diag, rewinds=0, extra=None):
                from meter import config as K
                m = Meter(name, "b", "m", arm, out_dir=d, diagnose=diag, config="bfcl", actual={"ctx": 16384, "threads": 4, "gen_timeout": 600, "max_tokens": 1}, config_dir=K.DIR)
                for i, ok in enumerate(passes):
                    m.begin("t%d" % i)
                    m.turn(100, 10); m.turn(120, 10, rewind=bool(rewinds))
                    m.end(ok, "official", extra=extra)
                return m.path
            base = mk("base", "plain", [True] * 7 + [False] * 5, {})
            good = {"mechanism": {"name": "rw", "counter": "rewinds"}, "parse_validated": True, "arm_calls_per_turn": 1, "deviations": [], "expected_diff": 0.6}
            # 発火 0 回 (h20d 型) → 方法の疑い、「理論が悪い」と書かない
            r = diagnose(mk("a", "x", [False] * 6 + [True] * 2, good, rewinds=0, extra={"needs_parallel": False}), base)
            self.assertEqual(r["method_doubt"], "あり"); self.assertEqual(r["classification"], "方法")
            # 全部そろえば「理論が悪い」と言える
            r = diagnose(mk("b", "x", [False] * 8 + [True] * 4, good, rewinds=1, extra={"needs_parallel": False}), base)
            self.assertEqual(r["classification"], "理論", r)
            # 宣言なし・全滅 → 強い疑い
            r = diagnose(mk("c", "x", [False] * 6, {}), base)
            self.assertGreaterEqual(r["strong"], 3)

    def test_config_catches_long_context_accident(self):
        """2026-12-02 の事故: BFCL long_context を ctx 16384 / BENCH_GEN_TIMEOUT 600 のまま回した → 設定の不一致で無効になる"""
        from meter import config as K
        with tempfile.TemporaryDirectory() as d:
            bad = Meter("lc_bad", "BFCL-V4 公式の手順", "q", "plain", out_dir=d, config="bfcl", config_category="long_context",
                        actual={"ctx": 16384, "threads": 4, "gen_timeout": 600, "max_tokens": 1024}, config_dir=K.DIR)
            self.assertFalse(bad._head["config_match"]); self.assertTrue(any("ctx" in x for x in bad._head["config_diffs"]))
            self.assertTrue(any("gen_timeout" in x for x in bad._head["config_diffs"]))
            ok = Meter("lc_ok", "BFCL-V4 公式の手順", "q", "plain", out_dir=d, config="bfcl", config_category="long_context",
                       actual={"ctx": 65536, "threads": 4, "gen_timeout": 3600, "max_tokens": 1024}, config_dir=K.DIR)
            self.assertTrue(ok._head["config_match"])
            self.assertEqual(K.compare(K.load("bfcl"), "simple_python", {"ctx": 16384, "threads": 4, "gen_timeout": 600, "max_tokens": 1}), [])
            miss = Meter("lc_miss", "b", "q", "plain", out_dir=d, config="bfcl", actual={"ctx": 16384}, config_dir=K.DIR)  # 未記録も不一致
            self.assertFalse(miss._head["config_match"])
            for m in (bad, ok):
                m.begin("t"); m.turn(10, 1); m.end(False, "x")
            # 取り込み側: 別ハッシュ (設定が変わった後) も無効
            head = dict(ok._head); head["config_hash"] = "deadbeef00"
            self.assertFalse(K.status(head, lambda n: K.load(n))[0])
            head["config_hash"] = K.config_hash(K.load("bfcl")); self.assertTrue(K.status(head, lambda n: K.load(n))[0])
            cfg = K.load("bfcl"); cfg["compatible_hashes"] = ["deadbeef00"]; head["config_hash"] = "deadbeef00"
            self.assertTrue(K.status(head, lambda n: cfg)[0])  # 互換の登録は例外

    def test_legacy(self):
        s = legacy_stats([{"per_turn": [[1000, 100, 5], [1300, 50, 6]]}])
        self.assertEqual((s["往復数(合計)"], s["文脈の最大(トークン)"]), (2, 1300))

    def test_precheck_blank_plan_fails_and_secret_leak(self):
        ok, msg = P.check_secrets({"secrets": {"env_names": ["X"], "read_policy": "one_line"}, "k": "sk-" + "a" * 30})
        self.assertFalse(ok)
        self.assertFalse(P.check_compaction({"compaction": {"mode": "every_turn", "why": "x"}})[0])
        self.assertFalse(P.check_approval({"approval": {"by": "coordinator", "at": "x", "ref": "y"}})[0])


if __name__ == "__main__":
    unittest.main()
