"""bench/mcp_do.py (N6 の murasaki_do) の単体テスト。モデルは回さない。
  python3 bench/tests/test_mcp_do.py
"""
import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mcp_do as D


class FakeMCP:
    def __init__(self):
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        if name == "read_text_file":
            return {"a.txt": "notes/b.txt", "notes/b.txt": "hello"}.get(args["path"], "Error: ENOENT " + args["path"])
        return "ok:" + name

    def close(self):
        pass


class TestDo(unittest.TestCase):
    def test_runs_in_order_with_refs(self):
        f = FakeMCP(); d = D.Do(f)
        r = d.call("murasaki_do", {"steps": [
            {"tool": "read_text_file", "args": {"path": "a.txt"}, "name": "p"},
            {"tool": "read_text_file", "args": {"path": "$p"}},
            {"tool": "write_file", "args": {"path": "out.txt", "content": "got ${2}!"}}]})
        self.assertEqual([c[1] for c in f.calls], [{"path": "a.txt"}, {"path": "notes/b.txt"}, {"path": "out.txt", "content": "got hello!"}])
        self.assertIn("[1 p] read_text_file:\nnotes/b.txt", r)
        self.assertIn("[3] write_file:\nok:write_file", r)
        self.assertEqual(d.stat, {"do_calls": 1, "do_steps": 3, "do_err_stop": 0})

    def test_stops_at_first_error(self):
        f = FakeMCP(); d = D.Do(f)
        r = d.call("murasaki_do", {"steps": [
            {"tool": "read_text_file", "args": {"path": "a.txt"}},
            {"tool": "read_text_file", "args": {"path": "missing"}},
            {"tool": "write_file", "args": {"path": "x", "content": "y"}}]})
        self.assertEqual(len(f.calls), 2)  # 3 段目は走らない
        self.assertIn("Error: ENOENT missing", r)
        self.assertIn("Stopped at step 2 of 3", r)
        self.assertIn("notes/b.txt", r)  # それまでの結果も返す
        self.assertEqual(d.stat["do_err_stop"], 1)

    def test_passthrough_and_bad_input(self):
        f = FakeMCP(); d = D.Do(f)
        self.assertEqual(d.call("list_directory", {"path": "."}), "ok:list_directory")
        self.assertTrue(d.call("murasaki_do", {"steps": []}).startswith("Error"))
        r = d.call("murasaki_do", {"steps": '[{"tool": "list_directory", "args": {"path": "."}}]'})  # 文字列の配列も受ける
        self.assertIn("ok:list_directory", r)
        r = d.call("murasaki_do", {"steps": [{"tool": "murasaki_do", "args": {}}]})  # 入れ子は断る
        self.assertIn("Stopped at step 1", r)

    def test_no_truncation_beyond_plain_cap(self):
        class Big(FakeMCP):
            def call(self, name, args):
                return "x" * 30000
        r = D.Do(Big()).call("murasaki_do", {"steps": [{"tool": "t", "args": {}}, {"tool": "t", "args": {}}]})
        self.assertEqual(r.count("x"), 2 * D.STEP_CAP)  # 段ごとに素の腕と同じ 20000、まとめた結果は切らない

    def test_is_error_flag_stops_without_error_prefix(self):
        class Checked(FakeMCP):  # 本物の MCP: 失敗は isError で、文は "Access denied ..." のように "Error" で始まらない
            def call_checked(self, name, args):
                self.calls.append((name, args))
                return ("Access denied - outside", True) if args.get("path") == "bad" else ("fine", False)
        f = Checked(); d = D.Do(f)
        r = d.call("murasaki_do", {"steps": [{"tool": "read_text_file", "args": {"path": "bad"}}, {"tool": "read_text_file", "args": {"path": "ok"}}]})
        self.assertEqual(len(f.calls), 1)
        self.assertIn("Stopped at step 1 of 2", r)


if __name__ == "__main__":
    unittest.main()
