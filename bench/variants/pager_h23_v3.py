"""pager_h23_v3: pager_h23_v2 + step-wide print budget + fail-exhaustion & non-rubber-stamp verification.

Derived from generic execution failure modes:
1. Per-step cumulative print() cap (STEP_PRINT_CAP): catches `for x in items: print(x)` loops
   that bypass single-call PRINT_CAP and would otherwise get silently middle-sliced.
2. Verification gate improvements:
   - Requires at least one check step after VERIFY_MARKER (up to 2 blocks) so the model does not
     immediately rubber-stamp complete_task() on the very next turn without checking anything.
   - Adds a generic exhaustion reminder when complete_task(status='fail') is called.
   - Reminds to inspect truncated/OUT[...] items in code.
"""
import ast
import os
import sys

sys.path.insert(0, os.path.dirname(__file__))
import shape
from pager import PAGER
from pager_h23 import ACTION_PRELUDE
from pager_h23_v2 import (
    MAX_SINGLE_OUTPUT_CHARS,
    PRINT_CAP,
    VERIFY_MARKER,
    compact_messages,
    Variant as H23V2,
)

STEP_PRINT_CAP = int(os.environ.get("PAGER_STEP_PRINT_CAP", "10000"))

VERIFY_MSG_V3 = (
    VERIFY_MARKER + " complete_task was NOT executed yet. "
    "Re-read the Task instruction line by line and verify every required entity, count, filter, and side-effect "
    "using read-only API calls in a separate step before calling complete_task again. "
    "If any earlier output was truncated or stored in OUT[...], inspect all remaining items in code. "
    "Do NOT repeat side-effecting writes that were already performed; fix only what is missing."
)

VERIFY_FAIL_MSG_V3 = (
    VERIFY_MARKER + " You are about to finish with status='fail', which was NOT executed yet. "
    "Before giving up, verify in a separate step that you checked ALL relevant apps and accounts "
    "(email, messages, notes, splitwise, etc.) for missing info, funds, or alternative actions."
)

SHOW_CAP_PRELUDE_V3 = '''
_mur_step_chars = 0
_mur_step_omitted = False
if "__mur_show" in globals():
    try:
        _mur_show_cap_v3_ready
    except NameError:
        _mur_show_cap_v3_ready = True
        _mur_base_show = __mur_show
        def __mur_show(*a, **k):
            global _mur_step_chars, _mur_step_omitted
            if len(a) == 1 and not k and isinstance(a[0], (list, tuple, dict)):
                s_len = len(str(a[0]))
                if s_len > 1000:
                    _mur_step_chars += 450
                    return _mur_base_show(*a, **k)
            txt = " ".join(map(str, a))
            if len(txt) > __PRINT_CAP__:
                OUT.append(a[0] if len(a) == 1 else a)
                idx = len(OUT) - 1
                msg = txt[:1200] + "\\n...[truncated %d chars; full value in OUT[%d]]...\\n" % (len(txt), idx) + txt[-400:]
                _mur_step_chars += len(msg)
                print(msg)
                return None
            if _mur_step_chars + len(txt) > __STEP_PRINT_CAP__:
                if not _mur_step_omitted:
                    _mur_step_omitted = True
                    print("[...step print budget (%d chars) exceeded; remaining output omitted. Filter or aggregate in code before printing.]" % __STEP_PRINT_CAP__)
                return None
            _mur_step_chars += len(txt)
            return _mur_base_show(*a, **k)
'''.strip().replace("__PRINT_CAP__", str(PRINT_CAP)).replace("__STEP_PRINT_CAP__", str(STEP_PRINT_CAP))

VERIFY_PRELUDE_V3 = '''
try:
    _mur_v3_gate_ready
except NameError:
    _mur_v3_gate_ready = True
    _mur_v3_base_getattr = _MurApis.__getattr__
    class _MurV3Sup:
        def __init__(self, base):
            self._b = base
        def __getattr__(self, name):
            if name == "complete_task":
                def done(*a, **k):
                    if _mur_v2_gate_on:
                        st = str(k.get("status", "success")).lower()
                        print(_mur_v3_fail_msg if st != "success" else _mur_v3_ok_msg)
                        return None
                    return self._b.complete_task(*a, **k)
                return done
            return getattr(self._b, name)
    def _mur_v3_getattr(self, app):
        r = _mur_v3_base_getattr(self, app)
        return _MurV3Sup(r) if app == "supervisor" else r
    _MurApis.__getattr__ = _mur_v3_getattr
'''.strip()


class Variant(H23V2):
    name = "pager_h23_v3"
    layer = H23V2.layer + " + step出力budget + 検証強制"
    about = "pager_h23_v2 に step累計print制限・検証空振り防止・fail前全アプリ確認を追加"

    def rewrite_messages(self, messages):
        compacted = compact_messages(messages, max_single_out=max(MAX_SINGLE_OUTPUT_CHARS, STEP_PRINT_CAP + 500))
        verify_idxs = [
            i for i, m in enumerate(compacted)
            if m.get("role") == "user" and isinstance(m.get("content"), str) and VERIFY_MARKER in m["content"]
        ]
        if not verify_idxs:
            self.verify_pending = True
        elif len(verify_idxs) >= 2:
            self.verify_pending = False
        else:
            last_v = verify_idxs[-1]
            ran_check_after = any(
                m.get("role") == "user" and isinstance(m.get("content"), str)
                and VERIFY_MARKER not in m["content"]
                for m in compacted[last_v + 1:]
            )
            self.verify_pending = not ran_check_after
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
            SHOW_CAP_PRELUDE_V3,
            "_mur_v3_ok_msg = %r" % VERIFY_MSG_V3,
            "_mur_v3_fail_msg = %r" % VERIFY_FAIL_MSG_V3,
            VERIFY_PRELUDE_V3,
            "_mur_v2_gate_on = %s" % ("True" if fire else "False"),
            body,
        ]
        return "\n".join(p for p in parts if p)
