import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "variants"))
import pager_h23_v3


class _FakeSup:
    def __init__(self):
        self.calls = []

    def complete_task(self, **k):
        self.calls.append(k)
        return "done"


class _FakeApis:
    def __init__(self):
        self.supervisor = _FakeSup()
        self.api_docs = type("D", (), {"show_api_doc": lambda *a, **k: {"parameters": []}})()


class TestPagerH23V3(unittest.TestCase):
    def test_step_print_budget_caps_loop_and_resets_next_step(self):
        v = pager_h23_v3.Variant(engine=None)
        ns = {"apis": _FakeApis()}
        code1 = v.rewrite_code("for i in range(60):\n    print(f'msg {i}: ' + 'a' * 250)")
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            exec(code1, ns)
        out1 = buf1.getvalue()
        self.assertIn("step print budget", out1)
        self.assertEqual(out1.count("step print budget"), 1)
        self.assertLess(len(out1), pager_h23_v3.STEP_PRINT_CAP + 500)

        code2 = v.rewrite_code("print('fresh step ok')")
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            exec(code2, ns)
        self.assertIn("fresh step ok", buf2.getvalue())

    def test_verify_gate_blocks_rubber_stamp_and_allows_after_check_step(self):
        v = pager_h23_v3.Variant(engine=None)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        msgs = [{"role": "user", "content": "Task: do work"}]
        v.rewrite_messages(msgs)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(v.rewrite_code("apis.supervisor.complete_task(answer='a')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)
        v_out1 = buf.getvalue()
        self.assertIn(pager_h23_v3.VERIFY_MARKER, v_out1)

        # Immediate rubber-stamp on next step should be blocked a 2nd time
        msgs.append({"role": "user", "content": "Output:\n```\n" + v_out1 + "\n```"})
        v.rewrite_messages(msgs)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            exec(v.rewrite_code("apis.supervisor.complete_task(answer='a')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)

        # After 2nd block (cap=2) or after a check step, complete_task proceeds
        msgs.append({"role": "user", "content": "Output:\n```\n" + buf2.getvalue() + "\n```"})
        v.rewrite_messages(msgs)
        exec(v.rewrite_code("apis.supervisor.complete_task(answer='a')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 1)

    def test_verify_gate_allows_after_one_check_step(self):
        v = pager_h23_v3.Variant(engine=None)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        msgs = [{"role": "user", "content": "Task: do work"}]
        v.rewrite_messages(msgs)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(v.rewrite_code("apis.supervisor.complete_task(status='fail')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)
        self.assertIn("status='fail'", buf.getvalue())

        msgs.append({"role": "user", "content": "Output:\n```\n" + buf.getvalue() + "\n```"})
        msgs.append({"role": "user", "content": "Output:\n```\nchecked email and notes\n```"})
        v.rewrite_messages(msgs)
        exec(v.rewrite_code("apis.supervisor.complete_task(status='fail')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 1)

    def test_syntax_error_passthrough(self):
        v = pager_h23_v3.Variant(engine=None)
        bad = "def broken(:"
        self.assertEqual(v.rewrite_code(bad), bad)


if __name__ == "__main__":
    unittest.main()
