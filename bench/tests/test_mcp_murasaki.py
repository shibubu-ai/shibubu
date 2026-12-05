"""bench/mcp_murasaki.py (mv0 凍結挙動 + mv1) の単体テスト。モデルは回さない。
  python3 bench/tests/test_mcp_murasaki.py
"""
import os, sys, unittest
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, ".."))
import mcp_murasaki as MM


class FakeMCP:
    def __init__(self, files=None, handlers=None):
        self.files = dict(files or {})
        self.handlers = dict(handlers or {})
        self.calls = []

    def call(self, name, args):
        self.calls.append((name, args))
        if name in self.handlers:
            return self.handlers[name](args)
        if name == "read_text_file":
            p = args.get("path", "")
            if p in self.files:
                return self.files[p]
            return "Error: ENOENT no such file: " + p
        if name == "write_file":
            self.files[args["path"]] = args.get("content", "")
            return "ok"
        if name == "edit_file":
            self.files[args["path"]] = args.get("content", "edited")
            return "ok"
        if name == "execute_sql":
            return "rows: 1"
        return "ok"

    def close(self):
        pass


class TestMcpMurasaki(unittest.TestCase):
    def test_paging_and_limits(self):
        big = "A" * (MM.PAGE * 4 + 500)
        f = FakeMCP(handlers={"read_big": lambda a: big})
        m = MM.Murasaki(f)
        r0 = m.call("read_big", {"id": 1})
        self.assertIn("murasaki_more", r0)
        self.assertIn("id=r1 offset=%d" % MM.PAGE, r0)
        self.assertEqual(m.stat["paged"], 1)
        for i in range(MM.MAX_MORE_PER_ID):
            ri = m.call("murasaki_more", {"id": "r1", "offset": MM.PAGE * (i + 1)})
            self.assertNotIn("page limit", ri)
        refused = m.call("murasaki_more", {"id": "r1", "offset": MM.PAGE * (MM.MAX_MORE_PER_ID + 1)})
        self.assertIn("page limit", refused)
        self.assertEqual(m.stat["more_refused"], 1)
        self.assertIn("unknown result id", m.call("murasaki_more", {"id": "r999", "offset": 0}))

    def test_mv0_confirms_new_write_and_sql(self):
        f = FakeMCP(files={"/existing.txt": "old content"})
        m = MM.Murasaki(f)
        # 新規ファイルでも mv0 は 1 回確認して止め、2 回目で実行する (凍結仕様)
        r1 = m.call("write_file", {"path": "/new.txt", "content": "hello"})
        self.assertIn("was not run yet", r1)
        self.assertNotIn("/new.txt", f.files)
        r2 = m.call("write_file", {"path": "/new.txt", "content": "hello"})
        self.assertEqual(r2, "ok")
        self.assertEqual(f.files["/new.txt"], "hello")
        # 破壊的 SQL も 1 回確認して止める
        s1 = m.call("execute_sql", {"sql": "DELETE FROM users WHERE id=1"})
        self.assertIn("was not run yet", s1)
        s2 = m.call("execute_sql", {"sql": "DELETE FROM users WHERE id=1"})
        self.assertEqual(s2, "rows: 1")
        self.assertEqual(m.stat["checked"], 2)

    def test_mv1_skips_new_write_and_sql_but_confirms_overwrite_and_edit(self):
        f = FakeMCP(files={"/existing.txt": "old content"})
        m = MM.Murasaki(f, skip_new_write=True, confirm_sql=False)
        # 新規ファイルは即実行
        r_new = m.call("write_file", {"path": "/new.txt", "content": "hello"})
        self.assertEqual(r_new, "ok")
        self.assertEqual(f.files["/new.txt"], "hello")
        self.assertEqual(m.stat["new_write_skip"], 1)
        self.assertEqual(m.stat["checked"], 0)
        # 既存ファイル上書きは確認あり
        r_ov1 = m.call("write_file", {"path": "/existing.txt", "content": "new"})
        self.assertIn("was not run yet", r_ov1)
        self.assertIn("old content", r_ov1)
        self.assertEqual(f.files["/existing.txt"], "old content")
        r_ov2 = m.call("write_file", {"path": "/existing.txt", "content": "new"})
        self.assertEqual(r_ov2, "ok")
        self.assertEqual(f.files["/existing.txt"], "new")
        # edit_file は常に確認あり
        r_ed = m.call("edit_file", {"path": "/missing.txt", "content": "x"})
        self.assertIn("was not run yet", r_ed)
        # confirm_sql=False なので SQL は確認なしで即実行
        s1 = m.call("execute_sql", {"sql": "UPDATE t SET a=1"})
        self.assertEqual(s1, "rows: 1")

    def test_repeat_error_stopped_once(self):
        f = FakeMCP(handlers={"bad": lambda a: "Error: boom"})
        m = MM.Murasaki(f)
        r1 = m.call("bad", {"x": 1})
        self.assertEqual(r1, "Error: boom")
        r2 = m.call("bad", {"x": 1})
        self.assertIn("just failed with", r2)
        self.assertEqual(m.stat["err_stop"], 1)
        self.assertEqual(len(f.calls), 1)
        # 3 回目は確認済みなので再実行を許す
        r3 = m.call("bad", {"x": 1})
        self.assertEqual(r3, "Error: boom")
        self.assertEqual(len(f.calls), 2)

    def test_compact_levels(self):
        f = FakeMCP()
        m = MM.Murasaki(f)
        msgs = [{"role": "tool", "content": "X" * 1000} for _ in range(5)]
        m.compact(msgs)
        # 直近 KEEP_FULL (3) 件は全文、古い 2 件は STUB_HEAD に縮む
        self.assertIn("older result trimmed", msgs[0]["content"])
        self.assertIn("older result trimmed", msgs[1]["content"])
        self.assertEqual(len(msgs[2]["content"]), 1000)
        self.assertEqual(len(msgs[4]["content"]), 1000)
        # CTX_CAP_CHARS 超えで lv=2 (直近 1 件のみ全文、他は 150 字)
        msgs.append({"role": "tool", "content": "Y" * (MM.CTX_CAP_CHARS + 100)})
        m.compact(msgs)
        self.assertIn("older result trimmed", msgs[2]["content"])
        self.assertEqual(len(msgs[-1]["content"]), MM.CTX_CAP_CHARS + 100)


if __name__ == "__main__":
    unittest.main()
