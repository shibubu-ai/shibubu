import os
import sys
import unittest

BENCH_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if BENCH_DIR not in sys.path:
    sys.path.insert(0, BENCH_DIR)

import mcpmark_run


class FakeEng:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def chat(self, msgs, tools=None, max_tokens=None):
        self.calls.append({"msgs": msgs, "max_tokens": max_tokens})
        return self.responses.pop(0)


class TestMcpmarkTruncation(unittest.TestCase):
    def test_step_plain_uses_4096_and_detects_length_truncation(self):
        eng = FakeEng([
            {
                "usage": {"prompt_tokens": 100, "completion_tokens": 4096},
                "timings": {"prompt_ms": 10.0, "predicted_ms": 20.0},
                "choices": [{"finish_reason": "length", "message": {"content": "partial thought..."}}],
            },
            {
                "usage": {"prompt_tokens": 120, "completion_tokens": 50},
                "timings": {"prompt_ms": 5.0, "predicted_ms": 5.0},
                "choices": [{"finish_reason": "stop", "message": {"content": "done"}}],
            },
        ])
        acc = {"prompt_tok": 0, "gen_tok": 0, "prompt_ms": 0.0, "gen_ms": 0.0}
        text1, calls1, trunc1 = mcpmark_run.step_plain(eng, [{"role": "user", "content": "hi"}], [], acc)
        self.assertGreaterEqual(eng.calls[0]["max_tokens"], 4096)
        self.assertEqual(calls1, [])
        self.assertTrue(trunc1)
        self.assertEqual(text1, "partial thought...")

        text2, calls2, trunc2 = mcpmark_run.step_plain(eng, [{"role": "user", "content": "continue"}], [], acc)
        self.assertEqual(calls2, [])
        self.assertFalse(trunc2)
        self.assertEqual(text2, "done")


if __name__ == "__main__":
    unittest.main()
