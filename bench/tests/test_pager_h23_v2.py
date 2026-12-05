import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "variants"))
import pager_h23_v2 as V


class FakeEngine:
    port = 8190
    base_url = "http://127.0.0.1:8190/v1"


class _FakeSupervisor:
    def __init__(self):
        self.calls = []

    def complete_task(self, **kwargs):
        self.calls.append(kwargs)
        return "DONE"


class _FakeApis:
    def __init__(self):
        self.supervisor = _FakeSupervisor()


class TestPagerH23V2(unittest.TestCase):
    def test_compact_messages_only_when_over_budget(self):
        msgs = [
            {"role": "user", "content": "Task: do something"},
            {"role": "assistant", "content": "print(1)"},
            {"role": "user", "content": "Output:\n```\n" + ("x" * 2000) + "\n```"},
            {"role": "assistant", "content": "print(2)"},
            {"role": "user", "content": "Output:\n```\n" + ("y" * 2000) + "\n```"},
        ]
        kept = V.compact_messages(msgs, max_chars=10000, keep_recent=2)
        self.assertEqual(kept[2]["content"], msgs[2]["content"])
        compacted = V.compact_messages(msgs, max_chars=3000, keep_recent=2)
        self.assertIn("[earlier output compacted:", compacted[2]["content"])
        self.assertEqual(compacted[4]["content"], msgs[4]["content"])

    def test_huge_latest_output_is_bounded_and_verify_marker_survives_compaction(self):
        v = V.Variant(FakeEngine())
        msgs = [
            {"role": "user", "content": "Task: do something"},
            {"role": "assistant", "content": "apis.supervisor.complete_task()"},
            {"role": "user", "content": "Output:\n```\n" + V.VERIFY_MSG + (" " * 400) + "\n```"},
            {"role": "assistant", "content": "for i in range(100): print(i)"},
            {"role": "user", "content": "Output:\n```\n" + ("z" * 12000) + "\n```"},
        ]
        out = v.rewrite_messages(msgs)
        # Latest huge output must be truncated below 8000 chars
        self.assertIn("[output truncated: 12016 chars]", out[-1]["content"])
        self.assertLess(len(out[-1]["content"]), 7000)
        # Verify marker must survive compaction so second complete_task is NOT re-blocked
        compacted = V.compact_messages(msgs, max_chars=2000, keep_recent=2)
        v.verify_pending = True
        out2 = v.rewrite_messages(compacted)
        self.assertFalse(v.verify_pending)
        self.assertTrue(any(V.VERIFY_MARKER in (m.get("content") or "") for m in out2))

    def test_verify_gate_executes_end_to_end_with_comments_and_quotes(self):
        v = V.Variant(FakeEngine())
        msgs1 = [{"role": "user", "content": "Task: send an email to Alice"}]
        v.rewrite_messages(msgs1)
        # Includes comments & double quotes so ast.unparse differs from raw input
        raw_code = '# comment\napis.supervisor.complete_task(answer="ok")\n'
        code1 = v.rewrite_code(raw_code)
        self.assertIn("_mur_v2_gate_on = True", code1)

        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code1, ns)
        self.assertIn("[Verification required]", buf.getvalue())
        self.assertEqual(fake_apis.supervisor.calls, [])

        # Second call after verification passes through and strips answer (action task)
        msgs2 = msgs1 + [
            {"role": "assistant", "content": raw_code},
            {"role": "user", "content": "Output:\n```\n" + V.VERIFY_MSG + "\n```"},
        ]
        v.rewrite_messages(msgs2)
        code2 = v.rewrite_code(raw_code)
        self.assertIn("_mur_v2_gate_on = False", code2)
        with contextlib.redirect_stdout(io.StringIO()):
            exec(code2, ns)
        self.assertEqual(fake_apis.supervisor.calls, [{}])

    def test_syntax_error_passes_through_cleanly(self):
        v = V.Variant(FakeEngine())
        v.rewrite_messages([{"role": "user", "content": "Task: find the song"}])
        bad = "def broken(:"
        self.assertEqual(v.rewrite_code(bad), bad)

    def test_show_cap_bounds_large_string_print(self):
        v = V.Variant(FakeEngine())
        v.rewrite_messages([{"role": "user", "content": "Task: find the song"}])
        code = v.rewrite_code('print("A" * 5000)')
        ns = {"apis": _FakeApis()}
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(code, ns)
        out = buf.getvalue()
        self.assertIn("truncated 5000 chars", out)
        self.assertLess(len(out), 2000)
        self.assertEqual(len(ns["OUT"]), 1)


if __name__ == "__main__":
    unittest.main()
