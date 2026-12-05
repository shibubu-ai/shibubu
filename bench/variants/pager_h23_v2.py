"""pager_h23_v2: pager_h23 + #705 (context_overflow prevention) + #706 (pre-completion verification gate).

1. #705a (SHOW_CAP_PRELUDE): Bounds large string / multi-arg print() outputs that bypass shape.py's single-collection check.
2. #705b (compaction): When total message characters exceed MAX_CTX_CHARS, compacts older Output: messages while keeping the initial prompt and recent turns intact.
3. #706 (VERIFY_PRELUDE): Intercepts the first complete_task() call once per task so the model verifies every condition before finishing.
"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import shape
from pager import PAGER
from pager_h23 import ACTION_PRELUDE, Variant as H23

MAX_CTX_CHARS = int(os.environ.get("PAGER_MAX_CTX_CHARS", "54000"))
KEEP_RECENT_MSGS = int(os.environ.get("PAGER_KEEP_RECENT", "6"))
MAX_SINGLE_OUTPUT_CHARS = int(os.environ.get("PAGER_MAX_SINGLE_OUT", "8000"))
PRINT_CAP = int(os.environ.get("PAGER_PRINT_CAP", "2500"))

VERIFY_MARKER = "[Verification required]"
VERIFY_MSG = (
    VERIFY_MARKER + " complete_task was NOT executed yet. "
    "Re-read the Task instruction line by line and verify every required entity, count, filter, and side-effect "
    "using read-only API calls. Do NOT repeat side-effecting writes that were already performed; "
    "fix only what is missing, or if everything is already satisfied, call complete_task again."
)

SHOW_CAP_PRELUDE = '''
if "__mur_show" in globals():
    try:
        _mur_show_cap_ready
    except NameError:
        _mur_show_cap_ready = True
        _mur_base_show = __mur_show
        def __mur_show(*a, **k):
            if len(a) == 1 and not k and isinstance(a[0], (list, tuple, dict)):
                return _mur_base_show(*a, **k)
            txt = " ".join(map(str, a))
            if len(txt) > __PRINT_CAP__:
                OUT.append(a[0] if len(a) == 1 else a)
                idx = len(OUT) - 1
                print(txt[:1200] + "\\n...[truncated %d chars; full value in OUT[%d]]...\\n" % (len(txt), idx) + txt[-400:])
                return None
            return _mur_base_show(*a, **k)
'''.strip().replace("__PRINT_CAP__", str(PRINT_CAP))

VERIFY_PRELUDE = '''
try:
    _mur_v2_gate_ready
except NameError:
    _mur_v2_gate_ready = True
    _mur_v2_base_getattr = _MurApis.__getattr__
    class _MurV2Sup:
        def __init__(self, base):
            self._b = base
        def __getattr__(self, name):
            if name == "complete_task":
                def done(*a, **k):
                    if _mur_v2_gate_on:
                        print(%r)
                        return None
                    return self._b.complete_task(*a, **k)
                return done
            return getattr(self._b, name)
    def _mur_v2_getattr(self, app):
        r = _mur_v2_base_getattr(self, app)
        return _MurV2Sup(r) if app == "supervisor" else r
    _MurApis.__getattr__ = _mur_v2_getattr
'''.strip() % VERIFY_MSG


def compact_messages(messages, max_chars=MAX_CTX_CHARS, keep_recent=KEEP_RECENT_MSGS, max_single_out=MAX_SINGLE_OUTPUT_CHARS):
    """Bound oversized single Output: messages (even the latest) and compact older outputs when over max_chars."""
    out = [dict(m) for m in messages]
    for i in range(1, len(out)):
        c = out[i].get("content")
        if out[i].get("role") == "user" and isinstance(c, str) and c.startswith("Output:") and len(c) > max_single_out:
            out[i]["content"] = c[:4000] + ("\n...[output truncated: %d chars]...\n" % len(c)) + c[-2000:]
    total = sum(len(m.get("content") or "") for m in out if isinstance(m.get("content"), str))
    if total <= max_chars or len(out) <= keep_recent + 1:
        return out
    cutoff = len(out) - keep_recent
    for i in range(1, cutoff):
        c = out[i].get("content")
        if out[i].get("role") == "user" and isinstance(c, str) and c.startswith("Output:") and len(c) > 400:
            new_c = c[:220] + ("\n...[earlier output compacted: %d chars]...\n" % len(c)) + c[-120:]
            total -= len(c) - len(new_c)
            out[i]["content"] = new_c
            if total <= max_chars:
                break
    return out


class Variant(H23):
    name = "pager_h23_v2"
    layer = H23.layer + " + overflow防止 + 完了前検証"
    about = "pager_h23 に #705 (長文print制限・履歴圧縮) と #706 (初回complete_task検証ゲート) を追加"

    def __init__(self, engine):
        super().__init__(engine)
        self.verify_pending = False

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        compacted = compact_messages(messages)
        already_verified = any(
            m.get("role") == "user" and isinstance(m.get("content"), str) and VERIFY_MARKER in m["content"]
            for m in compacted
        )
        self.verify_pending = not already_verified
        return compacted

    def rewrite_code(self, code):
        try:
            ast.parse(code)
        except SyntaxError:
            return code
        shaped = shape.transform(code)
        prelude_head = shape.PRELUDE.strip() + "\n"
        assert shaped.startswith(prelude_head)
        body = shaped[len(prelude_head):]
        fire = self.verify_pending and ("complete_task(" in code)
        parts = [
            shape.PRELUDE.strip(),
            PAGER,
            ACTION_PRELUDE if self.kind == "action" else "",
            SHOW_CAP_PRELUDE,
            VERIFY_PRELUDE,
            "_mur_v2_gate_on = %s" % ("True" if fire else "False"),
            body,
        ]
        return "\n".join(p for p in parts if p)
