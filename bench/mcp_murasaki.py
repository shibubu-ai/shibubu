"""mcp_murasaki_v0: MCPMark の足場の「道具を呼ぶところ」を薄く包む murasaki の腕 (SPEC の 23:20Z の節)。本体 (MCPMark) は触らない。
  1. 紙めくり: 長い道具の結果は先頭だけ返し、続きは murasaki_more(id, offset) で読む (文字数の上限で決める)
  2. 取り消せない書き込みの前の確かめ: 上書き・削除・書き換えの呼び出しは、1 回目は実行せず、いまの状態を読んで添えて返す。
     同じ呼び出しがもう一度来たら実行する (確かめは同じ呼び出しにつき 1 回だけ。往復は書き込みの数だけ増える)
  3. 同じ失敗の繰り返し止め: 直前と同じ呼び出しが直前にエラーだったら、実行せず、エラー文を添えて 1 回だけ止める
使い方: m = Murasaki(mcp, readonly); tools += more_tool(); 呼び出しは m.call(name, args)。mcpmark_run.py の腕 "plain+mv0" と、
mcpmark_cloud.py (run_task をそのまま使う) の両方から同じように使える。
"""
import json, re

PAGE = 8000  # 1 ページの文字数の上限 (文字数で決める。3000 では長い本文を 50 回めくる例が出た: Opus 4.5 の find_math_paper)
MAX_MORE_PER_ID = 3  # 1 つの結果をめくれるのは続きを 3 回まで (1 ページ目と合わせ 4 ページ = 32000 文字)
MAX_MORE_TOTAL = 10  # 1 課題でめくれる回数の合計
# 4. 文脈を膨らませない (Opus 4.5 の find_math_paper は別々の結果を読み続けて文脈が 10 万トークンを超え、1 往復が約 0.5 ドルになった)
KEEP_FULL = 3     # 直近の道具の結果 3 つは全文のまま
STUB_HEAD = 400   # それより古い結果は先頭だけ残し、あとは「捨てた」の印にする (読み直したければ同じ道具をもう一度呼ぶ)
CTX_CAP_CHARS = 60000  # 文脈の文字数の上限。超えたら直近 1 つだけ全文にして、古い結果をさらに 150 文字に縮める
STUB_HEAD_TIGHT = 150
DESTRUCTIVE_SQL = re.compile(r"\b(delete|update|drop|truncate|alter)\b", re.I)
WRITE_TOOLS = {"write_file", "edit_file", "move_file"}

MORE_TOOL = {"type": "function", "function": {
    "name": "murasaki_more",
    "description": "Read the next page of a long tool result that was cut. Arguments: id (the result id shown in the cut note) and offset (character offset to continue from).",
    "parameters": {"type": "object", "properties": {"id": {"type": "string"}, "offset": {"type": "integer"}}, "required": ["id", "offset"]}}}


def more_tool():
    return [MORE_TOOL]


class Murasaki:
    def __init__(self, mcp, readonly=(), skip_new_write=False, confirm_sql=True):
        self.mcp, self.readonly = mcp, set(readonly)
        self.skip_new_write, self.confirm_sql = skip_new_write, confirm_sql
        self.pages, self.confirmed, self.last = {}, set(), None
        self.more_id, self.more_total = {}, 0
        self.level = {}  # last = (key, result, was_error)
        self.stat = {"paged": 0, "checked": 0, "err_stop": 0, "more": 0, "more_refused": 0, "new_write_skip": 0}

    def _key(self, n, a):
        return n + " " + json.dumps(a, sort_keys=True, ensure_ascii=False)

    def _paged(self, res):
        if len(res) <= PAGE:
            return res
        rid = "r%d" % (len(self.pages) + 1)
        self.pages[rid] = res
        self.stat["paged"] += 1
        return res[:PAGE] + "\n[cut: showing characters 0-%d of %d. Call murasaki_more with id=%s offset=%d to continue]" % (PAGE, len(res), rid, PAGE)

    def _state(self, n, a):
        """確かめの材料: 書き込み先が既にあれば、その先頭を読む。"""
        p = a.get("path") or a.get("destination")
        if not p:
            return ""
        try:
            r = self.mcp.call("read_text_file", {"path": p, "head": 20})
        except Exception:
            return ""
        return "" if r.startswith("Error") else "Current content of %s (first lines):\n%s" % (p, r[:1500])

    def call(self, n, a):
        if n == "murasaki_more":
            t = self.pages.get(str(a.get("id")), "")
            o = int(a.get("offset") or 0)
            if not t:
                return "Error: unknown result id"
            rid = str(a["id"])
            self.more_id[rid] = self.more_id.get(rid, 0) + 1
            self.more_total += 1
            self.stat["more"] += 1
            if self.more_id[rid] > MAX_MORE_PER_ID or self.more_total > MAX_MORE_TOTAL:
                self.stat["more_refused"] += 1
                return ("Note from the system: the page limit for this result was reached; no more pages are given. "
                        "Work with what you have read, or use a more specific tool call (search, a smaller range, head/tail) instead of paging.")
            chunk = t[o:o + PAGE]
            tail = "" if o + PAGE >= len(t) else "\n[cut: characters %d-%d of %d. Call murasaki_more with id=%s offset=%d to continue]" % (o, o + PAGE, len(t), a["id"], o + PAGE)
            return chunk + tail
        key = self._key(n, a)
        if self.last and self.last[0] == key and self.last[2] and ("e", key) not in self.confirmed:
            self.confirmed.add(("e", key)); self.stat["err_stop"] += 1
            return "Note from the system: this exact call (same tool, same arguments) just failed with:\n%s\nIt was not run again. Change the arguments or use another tool." % self.last[1][:800]
        is_file_write = n in WRITE_TOOLS
        is_sql_write = self.confirm_sql and (n in ("execute_sql",) and bool(DESTRUCTIVE_SQL.search(str(a.get("sql", "")))))
        irreversible = is_file_write or is_sql_write
        if irreversible and n not in self.readonly and ("c", key) not in self.confirmed:
            st = self._state(n, a) if is_file_write else ""
            if is_file_write and self.skip_new_write and n != "edit_file" and not st:
                self.stat["new_write_skip"] += 1
            else:
                self.confirmed.add(("c", key)); self.stat["checked"] += 1
                return ("Note from the system: this call changes or overwrites data and was not run yet. " + (st + "\n" if st else "")
                        + "If it is what you intend, make the same call again and it will run.")
        res = self.mcp.call(n, a)
        self.last = (key, res, res.startswith("Error"))
        return self._paged(res)

    def compact(self, msgs):
        """モデルを呼ぶ前に、古い道具の結果を先頭だけに縮める (呼び出しの記録と、モデル自身の文はそのまま)。"""
        idx = [i for i, m in enumerate(msgs) if m.get("role") == "tool"]
        total = sum(len(m.get("content") or "") for m in msgs)
        keep, head = KEEP_FULL, STUB_HEAD
        if total > CTX_CAP_CHARS:
            keep, head = 1, STUB_HEAD_TIGHT
        for i in idx[:-keep] if keep else idx:
            c = msgs[i].get("content") or ""
            done = self.level.get(id(msgs[i]), 0)
            lv = 2 if head == STUB_HEAD_TIGHT else 1
            if done >= lv or len(c) <= head + 80:
                continue
            msgs[i]["content"] = c[:head] + "\n... [older result trimmed: %d characters dropped; call the tool again if you need it]" % (len(c) - head)
            self.level[id(msgs[i])] = lv
            self.stat["trimmed"] = self.stat.get("trimmed", 0) + 1
        self.stat["ctx_chars_max"] = max(self.stat.get("ctx_chars_max", 0), sum(len(m.get("content") or "") for m in msgs))

    def close(self):
        self.mcp.close()
