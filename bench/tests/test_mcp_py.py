"""Unit tests for bench/mcp_py.py (N6 CodeAct plain+py and murasaki plain+mpy)."""
import os
import tempfile
import unittest
from bench import mcp_py


class FakeMCP:
    def __init__(self, root=None):
        self.log = []
        self.root = root
        self.closed = False

    def close(self):
        self.closed = True

    def call_checked(self, name, args):
        self.log.append((name, args))
        if name == "fail_tool":
            return "Error: permission denied", True
        if name == "list_directory":
            return "[FILE] a.txt\n[FILE] b.txt", False
        if name == "read_text_file":
            if self.root:
                p = os.path.join(self.root, args["path"])
                return open(p).read(), False
            return f"content of {args['path']}", False
        if name == "write_file":
            p = os.path.join(self.root, args["path"])
            with open(p, "w") as f:
                f.write(args["content"])
            return "wrote", False
        return "ok", False

    def call(self, name, args):
        text, _ = self.call_checked(name, args)
        return text


SPECS = [
    {"name": "list_directory", "annotations": {"readOnlyHint": True},
     "inputSchema": {"properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "read_text_file", "annotations": {"readOnlyHint": True},
     "inputSchema": {"properties": {"path": {"type": "string"}}, "required": ["path"]}},
    {"name": "write_file", "annotations": {"readOnlyHint": False},
     "inputSchema": {"properties": {"path": {"type": "string"}, "content": {"type": "string"}}, "required": ["path", "content"]}},
    {"name": "fail_tool", "inputSchema": {"properties": {}, "required": []}},
]


class TestMCPPy(unittest.TestCase):
    def test_batch_loop_and_print(self):
        fm = FakeMCP()
        py = mcp_py.Py(fm, SPECS)
        res = py.call("run_python", {"code": (
            "files = [l.split()[-1] for l in list_directory(path='.').splitlines()]\n"
            "for f in files:\n"
            "    print(read_text_file(path=f))\n"
        )})
        self.assertIn("content of a.txt", res)
        self.assertIn("content of b.txt", res)
        self.assertEqual(py.stat["do_calls"], 1)
        self.assertEqual(py.stat["do_steps"], 3)
        self.assertEqual(py.stat["do_err_stop"], 0)

    def test_stops_on_mcp_error(self):
        fm = FakeMCP()
        py = mcp_py.Py(fm, SPECS)
        res = py.call("run_python", {"code": (
            "print(read_text_file(path='a.txt'))\n"
            "fail_tool()\n"
            "print(read_text_file(path='b.txt'))\n"
        )})
        self.assertIn("content of a.txt", res)
        self.assertIn("permission denied", res)
        self.assertNotIn("content of b.txt", res)
        self.assertEqual(py.stat["do_err_stop"], 1)

    def test_passthrough_regular_tool(self):
        fm = FakeMCP()
        py = mcp_py.Py(fm, SPECS)
        res = py.call("read_text_file", {"path": "x.txt"})
        self.assertEqual(res, "content of x.txt")
        self.assertEqual(py.stat["do_calls"], 0)

    def test_signatures_format(self):
        sig = mcp_py.format_signatures(SPECS)
        self.assertIn("list_directory(path)", sig)
        self.assertIn("read_text_file(path)", sig)

    def test_mpy_ast_guard_blocks_import_and_eval(self):
        fm = FakeMCP()
        mpy = mcp_py.Py(fm, SPECS, ast_guard=True, atomic=True, cache_reads=True)
        res1 = mpy.call("run_python", {"code": "import os\nprint(os.getcwd())"})
        res2 = mpy.call("run_python", {"code": "eval('1+1')"})
        self.assertIn("N11 AST Guard", res1)
        self.assertIn("N11 AST Guard", res2)
        self.assertEqual(mpy.stat["ast_blocked"], 2)
        self.assertEqual(len(fm.log), 0)

    def test_mpy_atomic_rollback_on_failure(self):
        with tempfile.TemporaryDirectory() as d:
            p_a = os.path.join(d, "a.txt")
            p_new = os.path.join(d, "new.txt")
            with open(p_a, "w") as f:
                f.write("original")
            fm = FakeMCP(root=d)
            mpy = mcp_py.Py(fm, SPECS, ast_guard=True, atomic=True, cache_reads=True)
            res = mpy.call("run_python", {"code": (
                "write_file(path='a.txt', content='corrupted')\n"
                "write_file(path='new.txt', content='partial')\n"
                "fail_tool()\n"
            )})
            self.assertIn("G18 Rollback: restored 2 file(s)", res)
            with open(p_a) as f:
                self.assertEqual(f.read(), "original")
            self.assertFalse(os.path.exists(p_new))
            self.assertEqual(mpy.stat["rollbacks"], 1)

    def test_mpy_safe_import_and_close_delegation(self):
        fm = FakeMCP()
        mpy = mcp_py.Py(fm, SPECS, ast_guard=True, atomic=True, cache_reads=True)
        res = mpy.call("run_python", {"code": "import json\nprint(json.dumps({'ok': 1}))"})
        self.assertEqual(res, '{"ok": 1}')
        mpy.close()
        self.assertTrue(fm.closed)

    def test_mpy_read_cache_hits_on_repeated_readonly(self):
        fm = FakeMCP()
        mpy = mcp_py.Py(fm, SPECS, ast_guard=True, atomic=True, cache_reads=True)
        res = mpy.call("run_python", {"code": (
            "print(read_text_file(path='a.txt'))\n"
            "print(read_text_file(path='a.txt'))\n"
        )})
        self.assertEqual(res.count("content of a.txt"), 2)
        self.assertEqual(mpy.stat["cache_hits"], 1)
        self.assertEqual(mpy.stat["do_steps"], 1)


if __name__ == "__main__":
    unittest.main()
