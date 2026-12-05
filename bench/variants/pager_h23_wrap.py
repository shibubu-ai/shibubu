"""対照の腕 (spec 2、2026-12-01 15:52Z): pager_h23 と同じ包みを入れるが、答えは外さずそのまま通す。
元の説明: H23 段 1: pager に「答えの形を言語が決める」を重ねる (AppWorld)。

依頼文 (最初の発言の最後の "Task: " の行) を experiments/h23/answer_kind.py の kind_v2 で読み、やる用事なら、
モデルが complete_task に答えを入れても、ランタイムが答えを外して (answer=None で) 呼ぶ。答える用事なら何もしない。
決まりは train の依頼文だけで作った (dev では v1 が 89.5%、v2 は dev で見つけた誤りを直した版)。用事の答えは見ない。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "h23"))
from pager import Variant as Pager, PAGER
from answer_kind import kind_v2

ACTION_PRELUDE = '''
try:
    _mur_h23_ready
except NameError:
    _mur_h23_ready = True
    _mur_real_complete = _mur_real_apis.supervisor.complete_task
    class _MurSup:
        def __getattr__(self, name):
            if name == "complete_task":
                def done(*a, **k):
                    _mur_keep = k.get("answer", None)  # 対照: 答えを外さない (行数を pager_h23 と同じにして traceback の行番号をそろえる)
                    return _mur_real_complete(*a, **k)
                return done
            return getattr(_mur_real_apis.supervisor, name)
    _mur_sup = _MurSup()
    _MurApis.__getattr__ = (lambda f: (lambda self, app: _mur_sup if app == "supervisor" else f(self, app)))(_MurApis.__getattr__)
'''.strip()


class Variant(Pager):
    name = "pager_h23_wrap"
    layer = "言語 (一覧を最後までめくる + 答えの形を決める)"
    about = "対照: pager_h23 と同じ包みを入れるが、complete_task の答えは外さない"
    kind = None

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    self.kind = kind_v2(hits[-1])
        return super().rewrite_messages(messages)

    def rewrite_code(self, code):
        pre = PAGER + ("\n" + ACTION_PRELUDE if self.kind == "action" else "")
        return pre + "\n" + code
