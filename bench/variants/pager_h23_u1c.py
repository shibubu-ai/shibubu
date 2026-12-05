"""combo3 (2026-12-03、spec 2 の指定、U1 の 3 回目で最後): pager_h23 + U1 (view なし)。保存は combo1 の方式に戻す。
保存するのは「出力にエラーが出なかった往復のコードを順に並べた手順 + 最後のコード」全体 (最後の 1 行ではない)。
保存の前に OS が、その手順を新しい世界 (別の過程、同じ用事 id、種 100) で最初から流し直し、次を全部確かめる:
  (1) どの段も例外・エラー出力でない、(2) complete_task が最後まで通る、(3) 出力が元の実行と同じ (最後の段は必須、途中の段は元の記録で対応が取れる分)、
  (4) 書き込みの検査 (bench/datagen/holes.py の repeat_write: 同じ書き込みの繰り返しがない。お手本の解は使わないので write_count は調べない)。
通った手順だけを保存する。見せるのは同じ型 (id の _N 手前が同じ) の前の用事のものだけ。型の外のもの、金の解答、採点の結果は使わない。
保存先は環境変数 U1_STORE (json)。流し直しの結果は state[id]["replay"]。
"""
import glob, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23, PAGER, ACTION_PRELUDE
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "datagen"))
import holes

CODE = re.compile(r"```python\n(.*?)```", re.S)
ERR = re.compile(r"Execution failed|Traceback")
U1_NOTE = ("\n\nA saved procedure from an earlier task of the same kind that you finished in this session (the values in your task differ: "
           "keep the steps, change only what differs, and still check API docs when unsure):\n")
CAP_CHARS = 4000


def _norm(s):
    return re.sub(r"\s+", " ", s or "").strip()


class Variant(H23):
    name = "pager_h23_u1c"
    layer = H23.layer + " + 手順の使い回し (U1 3 回目: 手順全体を流し直して確かめてから保存)"
    about = "pager_h23 に、同じ型で門 (流し直して出力が同じ) を通った自分の手順 (エラーなしの往復のコード + 最後) を次の用事に見せる (combo3)"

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
        self.by_instr_rev = {v: k for k, v in self.by_instr.items()}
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
    def _idx(rec):
        """各 part の元の往復の添字 (エラーなしの往復の位置 + 最後のコード = len(turns))。"""
        turns = rec.get("turns", [])
        return [i for i, (c, o) in enumerate(turns) if not ERR.search(o or "") and c.strip()] + [len(turns)]

    @staticmethod
    def _gate1(rec):
        """最初の門 (U1 と同じ)。通れば保存候補の手順 (コードの並び) を返す: エラーなしの往復のコード + 最後のコード。"""
        final = rec.get("final") or ""
        if "complete_task(" not in final or re.search(r"status\s*=\s*['\"]fail", final):
            return None
        turns = rec.get("turns", [])
        if turns and ERR.search(turns[-1][1] or ""):
            return None
        parts = [turns[i][0].strip() for i in Variant._idx(rec)[:-1]] + [final.strip()]
        text = "\n\n".join(parts)
        if len(text) > CAP_CHARS:  # 切ると手順が壊れるので、長すぎるものは保存しない
            return None
        return parts

    def _orig_pairs(self, tid):
        """元の実行の (コード, 出力) の並び (AppWorld の記録 environment_io.md)。読めなければ None。"""
        root = os.environ.get("APPWORLD_ROOT", "")
        for p in glob.glob(os.path.join(root, "experiments", "outputs", self.experiment or "*", "tasks", tid, "logs", "environment_io.md")):
            try:
                t = open(p).read()
            except Exception:
                continue
            return re.findall(r"```python\n(.*?)```\s*```\n(.*?)```", t, re.S)
        return None

    def _prelude(self, tid):
        """流し直しで各段の前に付ける前置き (実際の実行と同じにする)。"""
        return PAGER + ("\n" + ACTION_PRELUDE if self.kind_of.get(tid) == "action" else "")

    def _replay(self, tid, parts):
        """新しい世界で手順を最初から流す。結果の辞書。"""
        import subprocess
        pre = self._prelude(tid)
        script = (
            "import json,sys,os\nfrom appworld import AppWorld\nd=json.load(sys.stdin)\n"
            "with AppWorld(task_id=d['tid'], experiment_name='u1c_replay_%d' % os.getpid(), random_seed=100, raise_on_extra_parameters=True) as w:\n"
            "    outs=[w.execute(c) for c in d['codes']]\n    done=bool(w.task_completed())\n"
            "    log=os.path.join(w.output_logs_directory,'api_calls.jsonl')\n"
            "    calls=[json.loads(l) for l in open(log) if l.strip()] if os.path.exists(log) else []\n"
            "sys.stdout.write('\\n@@RES@@'+json.dumps({'outs':outs,'done':done,'calls':calls}))\n")
        try:
            r = subprocess.run([sys.executable, "-c", script], input=json.dumps({"tid": tid, "codes": [pre + "\n" + c for c in parts]}),
                               capture_output=True, text=True, timeout=600)
            res = json.loads(r.stdout.split("@@RES@@")[-1])
            outs, done, calls = res["outs"], res["done"], res["calls"]
        except Exception as e:
            return {"ok": False, "why": "replay_exception:" + type(e).__name__}
        errs = [i for i, o in enumerate(outs) if ERR.search(o or "")]
        pairs = self._orig_pairs(tid)
        idx = self._idx(self.state.get(tid, {}))
        same_last, same_mid, diff, align = None, [], [], "no_pairs"
        if pairs is not None:
            # 元の往復の添字で 1 対 1 に取る (添字 = 元の turns の位置、最後のコードは turns の次)。後ろからの endswith 探しはやめた。
            align = "ok"
            for i, c in enumerate(parts):
                j = idx[i]
                last = i == len(parts) - 1
                if j >= len(pairs):
                    align = "pairs_short(%d<=%d)" % (len(pairs), j)
                    diff.append({"i": i, "orig_turn": j, "why": "no_orig_pair", "code80": _norm(c)[:80]})
                    if last:
                        same_last = False
                    else:
                        same_mid.append(False)
                    continue
                oc, oo = pairs[j]
                if not _norm(oc).endswith(_norm(c)) and align == "ok":
                    align = "code_mismatch@%d" % j  # 添字が元の往復とずれている (診断用に残す)
                same = _norm(oo) == _norm(outs[i])
                if last:
                    same_last = same
                else:
                    same_mid.append(same)
                if not same:
                    diff.append({"i": i, "orig_turn": j, "code80": _norm(c)[:80], "orig200": (oo or "")[:200], "replay200": (outs[i] or "")[:200],
                                 "orig_len": len(oo or ""), "replay_len": len(outs[i] or "")})
        for d in diff:
            print("[u1c-diff] %s %s" % (tid, json.dumps(d, ensure_ascii=False)), file=sys.stderr, flush=True)
        rp = holes.repeats(calls)
        ok = (not errs) and done and (same_last is not False) and all(same_mid) and not rp
        why = "" if ok else ("error" if errs else "not_completed" if not done else "output_differs" if (same_last is False or not all(same_mid)) else "repeat_write")
        return {"ok": ok, "steps": len(parts), "err_steps": errs, "completed": done, "same_last": same_last,
                "same_mid": "%d/%d" % (sum(same_mid), len(same_mid)), "repeat_write": len(rp), "why": why, "align": align,
                "n_pairs": None if pairs is None else len(pairs), "n_turns": len(self.state.get(tid, {}).get("turns", [])), "diff": diff}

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
                if m.get("role") == "user" and any(x.strip() == self.by_instr_rev.get(tid) for x in re.findall(r"^Task: (.+)$", c, re.M)):
                    turns, pending = [], None  # 指示文の見本の往復 (別の用事の作り物の出力) を手順に入れない。本物の用事の課題文より後だけ数える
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
                parts = self._gate1(srec)
                if not parts:
                    continue
                if "replay" not in srec:  # 流し直しは 1 回だけ (結果を記録に残す)
                    srec["replay"] = self._replay(sid, parts)
                    self._save()
                    print("[u1c] replay %s: %s" % (sid, json.dumps(srec["replay"])), file=sys.stderr, flush=True)
                if srec["replay"].get("ok"):
                    src = (j, "\n\n".join(parts))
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
