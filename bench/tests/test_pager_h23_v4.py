import contextlib
import io
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "variants"))
import pager
import pager_h23_v4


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


class _FakeEngine:
    def __init__(self, reply):
        self.reply = reply
        self.calls = 0

    def chat(self, messages, max_tokens=4, temperature=0):
        self.calls += 1
        return {"choices": [{"message": {"content": self.reply}}]}


class TestPagerH23V4(unittest.TestCase):
    def test_clean_action_task_finishes_with_zero_extra_steps_and_strips_answer(self):
        eng = _FakeEngine("No.")
        v = pager_h23_v4.Variant(engine=eng)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        msgs = [{"role": "user", "content": "Intro\nTask: Update my playlist."}]
        out_msgs = v.rewrite_messages(msgs)
        self.assertIn(pager.NOTE.strip(), out_msgs[0]["content"])
        self.assertEqual(v.kind, "action")
        self.assertFalse(v.struggled)

        # Clean run (0 errors, 0 truncation, status='success') -> NO verify bounce (+0 steps!), answer stripped
        exec(v.rewrite_code("apis.supervisor.complete_task(answer='Done!')"), ns)
        self.assertEqual(fake_apis.supervisor.calls, [{}])

    def test_clean_answer_task_preserves_answer_with_zero_extra_steps(self):
        eng = _FakeEngine("Yes")
        v = pager_h23_v4.Variant(engine=eng)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        msgs = [{"role": "user", "content": "Task: List top 6 artists in my playlists."}]
        v.rewrite_messages(msgs)
        self.assertEqual(v.kind, "answer")
        self.assertFalse(v.struggled)
        exec(v.rewrite_code("apis.supervisor.complete_task(answer='A, B, C')"), ns)
        self.assertEqual(fake_apis.supervisor.calls, [{"answer": "A, B, C"}])

    def test_struggled_task_triggers_verify_blocks_rubber_stamp_and_strips_answer(self):
        eng = _FakeEngine("No")
        v = pager_h23_v4.Variant(engine=eng)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        msgs = [{"role": "user", "content": "Task: Update playlist from texts."}]
        msgs.append({"role": "user", "content": "Output:\n```\n...[truncated 25000 chars; full value in OUT[0]]...\n```"})
        v.rewrite_messages(msgs)
        self.assertTrue(v.struggled)

        # 1st complete_task blocked because truncation occurred
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            exec(v.rewrite_code("apis.supervisor.complete_task(answer='Done!')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)
        self.assertIn(pager_h23_v4.VERIFY_MARKER, buf1.getvalue())

        # Immediate rubber-stamp retry blocked a 2nd time; classifier cached (calls==1)
        msgs.append({"role": "user", "content": "Output:\n```\n" + buf1.getvalue() + "\n```"})
        v.rewrite_messages(msgs)
        self.assertEqual(eng.calls, 1)
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            exec(v.rewrite_code("apis.supervisor.complete_task(answer='Done!')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)

        # After cap=2, complete_task runs with answer stripped
        msgs.append({"role": "user", "content": "Output:\n```\n" + buf2.getvalue() + "\n```"})
        v.rewrite_messages(msgs)
        exec(v.rewrite_code("apis.supervisor.complete_task(answer='Done!')"), ns)
        self.assertEqual(fake_apis.supervisor.calls, [{}])

    def test_error_count_and_status_fail_trigger_verify(self):
        eng = _FakeEngine("no")
        v = pager_h23_v4.Variant(engine=eng)
        fake_apis = _FakeApis()
        ns = {"apis": fake_apis}

        # Clean history, but status='fail' -> still intercepted!
        msgs = [{"role": "user", "content": "Task: Pay Catherine $250 on Venmo."}]
        v.rewrite_messages(msgs)
        self.assertFalse(v.struggled)
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            exec(v.rewrite_code("apis.supervisor.complete_task(status='fail')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 0)
        self.assertIn("ALL relevant apps", buf.getvalue())

        # After 1 check step, status='fail' is allowed through
        msgs.append({"role": "user", "content": "Output:\n```\n" + buf.getvalue() + "\n```"})
        msgs.append({"role": "user", "content": "Output:\n```\nchecked all apps\n```"})
        v.rewrite_messages(msgs)
        exec(v.rewrite_code("apis.supervisor.complete_task(status='fail')"), ns)
        self.assertEqual(len(fake_apis.supervisor.calls), 1)

        # >= 8 tracebacks sets struggled=True
        v2 = pager_h23_v4.Variant(engine=eng)
        err_msgs = [{"role": "user", "content": "Task: Pay Catherine."}] + [
            {"role": "user", "content": "Output:\n```\nExecution failed. Traceback:\nException\n```"}
            for _ in range(8)
        ]
        v2.rewrite_messages(err_msgs)
        self.assertTrue(v2.struggled)

    def test_16k_print_untouched_and_18k_guard_works(self):
        v = pager_h23_v4.Variant(engine=None)
        seen = []

        def custom_print(*a, **k):
            seen.append(a)
            print(*a, **k)

        ns = {"apis": _FakeApis(), "print": custom_print}
        ns["doc16k"] = "D" * 16900  # matches 270f1ff_3 (16911) / 2d9f728_2 (16917)
        buf0 = io.StringIO()
        with contextlib.redirect_stdout(buf0):
            exec(v.rewrite_code("print(doc16k)"), ns)
        self.assertNotIn("truncated", buf0.getvalue())
        self.assertEqual(len(seen), 1)

        # >18,000 single print -> truncated + stored in OUT[0]
        buf1 = io.StringIO()
        with contextlib.redirect_stdout(buf1):
            exec(v.rewrite_code("print('H' * 20000 + 'TAIL_END')"), ns)
        out1 = buf1.getvalue()
        self.assertIn("full value in OUT[0]", out1)
        self.assertIn("TAIL_END", out1)

        # >18,000 loop print -> capped once, resets next step
        buf2 = io.StringIO()
        with contextlib.redirect_stdout(buf2):
            exec(v.rewrite_code("for i in range(100):\n    print(f'msg {i}: ' + 'a' * 250)"), ns)
        out2 = buf2.getvalue()
        self.assertIn("step print budget", out2)
        self.assertEqual(out2.count("step print budget"), 1)
        self.assertLess(len(out2), pager_h23_v4.STEP_PRINT_CAP + 500)


if __name__ == "__main__":
    unittest.main()
