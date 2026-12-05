"""combo1 (2026-12-02、本人の案「数字が良く出たもの同士を組み合わせて測る」、spec 2 の指定): pager_h23 + view_v3 + U1 (手順の使い回し)。
U1 = 同じ型の前の用事 (_1 → _2、_3) を自分で解いて、終了の門を通ったコードの手順を OS が保存し、次の用事の課題文の直後に見せる。
モデルは違う所だけ直す。使うのはモデル自身が解いた同じ型のコードだけ (金の解答は使わない、型の外のものも使わない)。採点の結果は合図に使わない。
門 (implementer 5 の U1 と同じ): complete_task を呼んだ、失敗の申告 (status="fail") でない、最後の往復の前の出力がエラーでない。
保存する手順 = その用事で、出力にエラーが出なかった往復のコードを順に並べたもの + 最後のコード。
保存先は環境変数 U1_STORE (json)。同じ型を 1 つのジョブで続けて回す前提。回す箱が替わるときは json を持ち越す。
用事の id は dev の課題文 (公開) から引く (課題文は記録に出さない)。
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23_view3 import Variant as V3

CODE = re.compile(r"```python\n(.*?)```", re.S)
ERR = re.compile(r"Execution failed|Traceback")
U1_NOTE = ("\n\nA saved procedure from an earlier task of the same kind that you finished in this session (the values in your task differ: "
           "keep the steps, change only what differs, and still check API docs when unsure):\n")
CAP_CHARS = 4000


class Variant(V3):
    name = "pager_h23_view3_u1"
    layer = V3.layer + " + 手順の使い回し (U1)"
    about = "pager_h23_view3 に、同じ型で終了の門を通った自分のコードの手順を次の用事に見せる (combo1)"

    def __init__(self, engine):
        super().__init__(engine)
        self.store_path = os.environ.get("U1_STORE", os.path.expanduser("~/w/u1_store.json"))
        try:
            self.state = json.load(open(self.store_path))
        except Exception:
            self.state = {}
        from appworld import load_task_ids
        from appworld.task import Task
        ids = [t for t in os.environ.get("U1_IDS", "").split() if t] or load_task_ids(os.environ.get("U1_SPLIT", "dev"))
        self.by_instr = {Task.load(task_id=t).instruction: t for t in ids}
        self.cur = None

    def _save(self):
        tmp = self.store_path + ".tmp"
        json.dump(self.state, open(tmp, "w"), ensure_ascii=False)
        os.replace(tmp, self.store_path)

    def _tid_of(self, messages):
        hit = None
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                h = [x.strip() for x in re.findall(r"^Task: (.+)$", m["content"], re.M) if x.strip() in self.by_instr]
                if h:
                    hit = h[-1]
        return self.by_instr.get(hit)

    @staticmethod
    def _procedure(rec):
        """門を通れば保存する手順の文字列、通らなければ None。"""
        final = rec.get("final") or ""
        if "complete_task(" not in final or re.search(r"status\s*=\s*['\"]fail", final):
            return None
        turns = rec.get("turns", [])
        if turns and ERR.search(turns[-1][1] or ""):
            return None
        parts = [c for c, o in turns if not ERR.search(o or "")] + [final]
        text = "\n\n".join(p.strip() for p in parts if p.strip())
        return text[:CAP_CHARS]

    def rewrite_messages(self, messages):
        tid = self._tid_of(messages)
        if tid:
            self.cur = tid
            turns, pending = [], None
            for m in messages:
                c = m.get("content")
                if not isinstance(c, str):
                    continue
                if m.get("role") == "assistant":
                    mm = CODE.search(c)
                    pending = mm.group(1) if mm else None
                elif m.get("role") == "user" and c.startswith("Output:") and pending is not None:
                    turns.append([pending, c])
                    pending = None
            rec = self.state.setdefault(tid, {})
            rec["turns"] = turns
            self._save()
        messages = super().rewrite_messages(messages)
        if tid:
            g, k = tid.rsplit("_", 1)
            src = None
            for j in range(int(k) - 1, 0, -1):
                p = self._procedure(self.state.get("%s_%d" % (g, j), {}))
                if p:
                    src = (j, p)
                    break
            if src:
                self.state[tid]["u1_from"] = src[0]
                for m in messages:
                    if m.get("role") == "user" and isinstance(m.get("content"), str):
                        if U1_NOTE not in m["content"]:
                            m["content"] = m["content"].rstrip() + U1_NOTE + "```python\n" + src[1] + "\n```\n\n"
                        break
        return messages

    def rewrite_code(self, code):
        if self.cur:
            self.state.setdefault(self.cur, {})["final"] = code
            self._save()
        return super().rewrite_code(code)
