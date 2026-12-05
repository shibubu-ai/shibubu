"""combo5 (2026-12-03、spec 2 の指定): combo4 の腕 (pager_h23 + view_v3 + U1c) に「早すぎる完了申告の門」を足す。
直前 2 往復の出力が連続でエラー (Execution failed / Traceback) のとき、complete_task を呼ぶコードを 1 回だけ差し戻す。
差し戻しは complete_task を実行せず「まだ課題を実行していません」と出力して返す (課題は終わらない)。1 つの用事につき 1 回だけ。
門が見るのは会話の履歴の出力だけ。金の解答・採点の結果は使わない。差し戻した往復は U1c の保存手順に入れない。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
import pager_h23_view3_u1c as B

GATE_MSG = "まだ課題を実行していません"
ERR = B.U.ERR
GATE_PRELUDE = '''
try:
    _mur_gate_ready
except NameError:
    _mur_gate_ready = True
    _mur_gate_base = _MurApis.__getattr__
    class _MurGateSup:
        def __init__(self, base):
            self._b = base
        def __getattr__(self, name):
            if name == "complete_task":
                def done(*a, **k):
                    if _mur_gate_on:
                        print("%s")
                        return None
                    return self._b.complete_task(*a, **k)
                return done
            return getattr(self._b, name)
    def _mur_gate_getattr(self, app):
        r = _mur_gate_base(self, app)
        return _MurGateSup(r) if app == "supervisor" else r
    _MurApis.__getattr__ = _mur_gate_getattr
'''.strip() % GATE_MSG


class Variant(B.Variant):
    name = "pager_h23_view3_u1c_gate"
    layer = B.Variant.layer + " + 早すぎる完了申告の門"
    about = "combo4 の腕に、直前2往復が連続エラーのときの complete_task を1回だけ差し戻す門を足す (combo5)"

    def __init__(self, engine):
        super().__init__(engine)
        self.gate_on = False
        self.gate_log = []

    def rewrite_messages(self, messages):
        outs, used = [], False
        for m in messages:
            c = m.get("content")
            if m.get("role") == "user" and isinstance(c, str) and c.startswith("Output:"):
                outs.append(c)
                if GATE_MSG in c:
                    used = True
        # 指示文の見本の往復は先頭側にあるので、末尾 2 つだけ見れば本物の往復になる (本物が 2 未満なら発火しない)
        real = outs
        tid = self._tid_of(messages)
        if tid:
            ci = [i for i, m in enumerate(messages) if m.get("role") == "user" and isinstance(m.get("content"), str)
                  and any(x.strip() == self.by_instr_rev.get(tid) for x in re.findall(r"^Task: (.+)$", m["content"], re.M))]
            if ci:
                real = [m["content"] for m in messages[ci[-1] + 1:] if m.get("role") == "user"
                        and isinstance(m.get("content"), str) and m["content"].startswith("Output:")]
        self.gate_on = (not used) and len(real) >= 2 and all(ERR.search(o) for o in real[-2:])
        messages = super().rewrite_messages(messages)
        if tid:  # 差し戻した往復は保存手順に入れない
            rec = self.state.get(tid, {})
            t = rec.get("turns", [])
            f = [x for x in t if GATE_MSG not in x[1]]
            if len(f) != len(t):
                rec["turns"] = f
                self._save()
        return messages

    def rewrite_code(self, code):
        out = super().rewrite_code(code)
        fire = self.gate_on and "complete_task(" in code
        if fire:
            self.gate_log.append(self.cur)
            print("[gate] fire %s" % self.cur, file=sys.stderr, flush=True)
        assert out.endswith(code)
        head = out[:len(out) - len(code)]  # 前置き (PAGER など) の後・モデルのコードの前に門を入れる
        return head + GATE_PRELUDE + "\n_mur_gate_on = %s\n" % ("True" if fire else "False") + code
