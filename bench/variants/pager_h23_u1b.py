"""combo2 (2026-12-03、spec 2 の指定): pager_h23 + U1 の直し版 (view_v3 は付けない)。combo1 (pager_h23+view_v3+U1、3/12) の方法の穴 2 つを直す。
(1) 保存の前に OS が前の用事の解法を 1 回流し直し、出力が同じか確かめる門を足す (間違った手順を保存しない)。
    流し直し = 新しい世界 (同じ用事 id) で、保存するコード 1 本だけを実行する。通る条件: 実行が例外でない、complete_task が呼ばれた、
    出力が元の実行の同じコードの出力と同じ (元の出力は AppWorld の記録 environment_io.md から読む。読めないときは「例外でない + complete_task」だけ)。
    採点 (ground truth) は門に使わない。
(2) 保存するのは最後に通ったコード 1 本だけ (前の往復のコードは足さない)。同じ型 (id の _N 手前が同じ) の前の用事だけを使い、
    型の外のもの、金の解答は使わない。
門の最初の段 (U1 と同じ): complete_task を呼んだ、status="fail" でない、最後の往復の前の出力がエラーでない。
保存先は環境変数 U1_STORE (json)。記録 (流し直しの結果) は state[id]["replay"] に入る。
"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23, PAGER, ACTION_PRELUDE

CODE = re.compile(r"```python\n(.*?)```", re.S)
ERR = re.compile(r"Execution failed|Traceback")
U1_NOTE = ("\n\nA saved procedure from an earlier task of the same kind that you finished in this session (the values in your task differ: "
           "keep the steps, change only what differs, and still check API docs when unsure):\n")
CAP_CHARS = 4000


def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


class Variant(H23):
    name = "pager_h23_u1b"
    layer = H23.layer + " + 手順の使い回し (U1 直し版: 流し直しの門、最後の通ったコード 1 本)"
    about = "pager_h23 に、同じ型で門 (流し直して出力が同じ) を通った自分の最後のコードを次の用事に見せる (combo2)"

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
        self.experiment = os.environ.get("U1_EXPERIMENT", "")

    def _save(self):
        tmp = self.store_path + ".tmp"
        # AppWorld の世界を開くと組み込みの open が書き込み禁止になるので、os の口で書く
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC)
        try:
            os.write(fd, json.dumps(self.state, ensure_ascii=False).encode())
        finally:
            os.close(fd)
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
    def _gate1(rec):
        """U1 と同じ最初の門。通れば最後のコード 1 本を返す。"""
        final = rec.get("final") or ""
        if "complete_task(" not in final or re.search(r"status\s*=\s*['\"]fail", final):
            return None
        turns = rec.get("turns", [])
        if turns and ERR.search(turns[-1][1] or ""):
            return None
        return final.strip()[:CAP_CHARS]

    def _orig_output(self, tid):
        """元の実行の最後のコードの出力 (AppWorld の記録 environment_io.md の最後の Output)。読めなければ None。"""
        root = os.environ.get("APPWORLD_ROOT", "")
        for p in glob.glob(os.path.join(root, "experiments", "outputs", self.experiment or "*", "tasks", tid, "logs", "environment_io.md")):
            try:
                t = open(p).read()
            except Exception:
                continue
            outs = re.findall(r"```python\n.*?```\s*```\n(.*?)```", t, re.S)
            if outs:
                return outs[-1]
            return ""
        return None

    def _replay(self, tid, code):
        """新しい世界で保存するコード 1 本だけを流す。結果の辞書。"""
        # 代理は別スレッドで動き、AppWorld の世界はメインスレッドでしか開けないので、別の過程で流す
        import subprocess
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind_of.get(tid) == "action" else "")
        script = (
            "import json,sys\nfrom appworld import AppWorld\nd=json.load(sys.stdin)\n"
            "with AppWorld(task_id=d['tid'], experiment_name='u1b_replay', random_seed=100, raise_on_extra_parameters=True) as w:\n"
            "    o=w.execute(d['code'])\n    done=bool(w.task_completed())\n"
            "sys.stdout.write('\\n@@RES@@'+json.dumps({'out':o,'done':done}))\n")
        try:
            r = subprocess.run([sys.executable, "-c", script], input=json.dumps({"tid": tid, "code": pre + "\n" + code}),
                               capture_output=True, text=True, timeout=300)
            res = json.loads(r.stdout.split("@@RES@@")[-1])
            out, done = res["out"], res["done"]
        except Exception as e:
            return {"ok": False, "why": "replay_exception:" + type(e).__name__}
        err = bool(ERR.search(out or ""))
        orig = self._orig_output(tid)
        same = None if orig is None else (_norm(orig) == _norm(out))
        ok = (not err) and done and (same is not False)
        return {"ok": ok, "err": err, "completed": done, "same_output": same, "why": "" if ok else ("error" if err else "not_completed" if not done else "output_differs")}

    kind_of = {}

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
        messages = super().rewrite_messages(messages)  # H23: self.kind を決める
        if tid:
            self.kind_of[tid] = self.kind
            g, k = tid.rsplit("_", 1)
            src = None
            for j in range(int(k) - 1, 0, -1):
                sid = "%s_%d" % (g, j)
                srec = self.state.get(sid, {})
                code = self._gate1(srec)
                if not code:
                    continue
                if "replay" not in srec:  # 流し直しは 1 回だけ (結果を記録に残す)
                    srec["replay"] = self._replay(sid, code)
                    self._save()
                    print("[u1b] replay %s: %s" % (sid, json.dumps(srec["replay"])), file=sys.stderr, flush=True)
                if srec["replay"].get("ok"):
                    src = (j, code)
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
