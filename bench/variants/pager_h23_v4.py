"""pager_h23_v4: Way B (48-task all-metric sweet spot from full log audit).

1. H23 classification via model-self QUESTION_V2 (pager_h23m style, temperature=0, max_tokens=4, cached per task):
   - Fixes kind_v2 regex false-stripping of valid answers (recovers 09b0ee6_1/2/3)
   - Preserves ACTION_PRELUDE answer-stripping on genuine action tasks
   - Explicitly preserves pager.NOTE via super().rewrite_messages()
2. High-threshold 18,000-char output guard without shape.py's 1,000-char hiding:
   - Leaves 38/39 passing tasks in v1 100% untouched (no extra steps unpacking API docs or short lists)
   - Single print > 18,000 chars is saved in OUT[idx] with head 6,000 + tail 2,000 preview
   - Cumulative per-step print loop > 18,000 chars stops printing with a clear omission notice (resets each step)
   - History compaction above MAX_CTX_CHARS=48,000 bounds cumulative read_tokens on 25+ step tasks so even 48-task mean read_tokens beats plain
3. Struggle-triggered conditional verification gate (zero overhead on clean runs):
   - Fires on complete_task() ONLY when at least one struggle signal occurred:
     (a) complete_task(status != 'success') is called (always checked at runtime, e.g. premature status='fail')
     (b) an earlier output was truncated/omitted by the 18k guard or compaction
     (c) >= 8 execution tracebacks occurred in the task history
   - Clean passing tasks incur +0 extra steps, preserving v1's speed & token win over plain across all metrics.
"""
import hashlib
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(__file__))
from pager import PAGER, Variant as Pager
from pager_h23 import ACTION_PRELUDE
from pager_h23_v2 import VERIFY_MARKER, compact_messages
from pager_h23m import QUESTION_V2

MAX_CTX_CHARS = int(os.environ.get("PAGER_MAX_CTX_CHARS", "48000"))
KEEP_RECENT_MSGS = int(os.environ.get("PAGER_KEEP_RECENT", "6"))
PRINT_CAP = int(os.environ.get("PAGER_PRINT_CAP", "18000"))
STEP_PRINT_CAP = int(os.environ.get("PAGER_STEP_PRINT_CAP", "18000"))
MAX_SINGLE_OUTPUT_CHARS = int(os.environ.get("PAGER_MAX_SINGLE_OUT", str(STEP_PRINT_CAP + 500)))
ERR_VERIFY_THRESHOLD = int(os.environ.get("PAGER_ERR_VERIFY_THRESHOLD", "8"))

TRUNC_MARKERS = (
    "...[truncated ",
    "[...step print budget",
    "...[output truncated:",
    "...[earlier output compacted:",
)

VERIFY_MSG_V4 = (
    VERIFY_MARKER + " complete_task was NOT executed yet. "
    "Re-read the Task instruction line by line and verify every required entity, count, filter, and side-effect "
    "using read-only API calls in a separate step before calling complete_task again. "
    "If any earlier output was truncated or stored in OUT[...], inspect all remaining items in code. "
    "Do NOT repeat side-effecting writes that were already performed; fix only what is missing."
)

VERIFY_FAIL_MSG_V4 = (
    VERIFY_MARKER + " You are about to finish with status='fail', which was NOT executed yet. "
    "Before giving up, verify in a separate step that you checked ALL relevant apps and accounts "
    "(email, messages, notes, splitwise, etc.) for missing info, funds, or alternative actions."
)

PRINT_GUARD_PRELUDE = '''
_mur_step_chars = 0
_mur_step_omitted = False
try:
    OUT
except NameError:
    OUT = []
try:
    _mur_v4_print_ready
except NameError:
    _mur_v4_print_ready = True
    _mur_real_print = print
    def _mur_v4_print(*args, **kwargs):
        global _mur_step_chars, _mur_step_omitted
        if kwargs.get("file") is not None:
            return _mur_real_print(*args, **kwargs)
        sep = kwargs.get("sep", " ")
        if sep is None:
            sep = " "
        txt = sep.join(map(str, args))
        if len(txt) > __PRINT_CAP__:
            OUT.append(args[0] if len(args) == 1 else args)
            idx = len(OUT) - 1
            msg = txt[:6000] + "\\n...[truncated %d chars; full value in OUT[%d]]...\\n" % (len(txt), idx) + txt[-2000:]
            _mur_step_chars += len(msg)
            return _mur_real_print(msg)
        if _mur_step_chars + len(txt) > __STEP_PRINT_CAP__:
            if not _mur_step_omitted:
                _mur_step_omitted = True
                _mur_real_print("[...step print budget (%d chars) exceeded; remaining output omitted. Filter or aggregate in code before printing.]" % __STEP_PRINT_CAP__)
            return None
        _mur_step_chars += len(txt)
        return _mur_real_print(*args, **kwargs)
    print = _mur_v4_print
'''.strip().replace("__PRINT_CAP__", str(PRINT_CAP)).replace("__STEP_PRINT_CAP__", str(STEP_PRINT_CAP))

VERIFY_PRELUDE_V4 = '''
try:
    _mur_v4_gate_ready
except NameError:
    _mur_v4_gate_ready = True
    _mur_v4_base_getattr = _MurApis.__getattr__
    class _MurV4Sup:
        def __init__(self, base):
            self._b = base
        def __getattr__(self, name):
            if name == "complete_task":
                def done(*a, **k):
                    st = str(k.get("status", "success")).lower()
                    if _mur_v4_allow_gate and (_mur_v4_force_gate or st != "success"):
                        _mur_real_print(_mur_v4_fail_msg if st != "success" else _mur_v4_ok_msg)
                        return None
                    return self._b.complete_task(*a, **k)
                return done
            return getattr(self._b, name)
    def _mur_v4_getattr(self, app):
        r = _mur_v4_base_getattr(self, app)
        return _MurV4Sup(r) if app == "supervisor" else r
    _MurApis.__getattr__ = _mur_v4_getattr
'''.strip()


class Variant(Pager):
    name = "pager_h23_v4"
    layer = "言語 (pager + モデル自身H23 + 18k出力ガード/48k圧縮 + 条件付き検証ゲート)"
    about = "48件全指標勝利版: shape1000文字隠し撤廃・27B自身によるH23判定・18k出力ガード/48k圧縮・苦戦時限定検証ゲート"

    def __init__(self, engine):
        super().__init__(engine)
        self.kind = None
        self._asked = {}
        self.allow_gate = True
        self.struggled = False

    def _classify_task(self, task):
        h = hashlib.sha1(task.encode()).hexdigest()[:12]
        if h not in self._asked:
            if self.e is None:
                self._asked[h] = "answer"
            else:
                try:
                    r = self.e.chat(
                        [{"role": "user", "content": QUESTION_V2.format(task=task)}],
                        max_tokens=4,
                        temperature=0,
                    )
                    said = (r["choices"][0]["message"].get("content") or "").strip().lower()
                except Exception as ex:
                    said = "error:" + type(ex).__name__
                self._asked[h] = "answer" if said.startswith("yes") else "action" if said.startswith("no") else "answer"
                if os.environ.get("H23M_LOG"):
                    with open(os.environ["H23M_LOG"], "a") as f:
                        f.write(json.dumps({"task_sha": h, "said": said, "kind": self._asked[h]}) + "\n")
        return self._asked[h]

    def rewrite_messages(self, messages):
        out = [dict(m) for m in messages]
        for m in out:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    self.kind = self._classify_task(hits[-1])
        out = super().rewrite_messages(out)  # preserves pager.NOTE

        # Check struggle signals on full history before compaction slices error text
        err_count = sum(
            1 for m in out[1:]
            if m.get("role") == "user" and isinstance(m.get("content"), str)
            and ("Execution failed." in m["content"] or "Traceback" in m["content"])
        )
        compacted = compact_messages(
            out,
            max_chars=MAX_CTX_CHARS,
            keep_recent=KEEP_RECENT_MSGS,
            max_single_out=MAX_SINGLE_OUTPUT_CHARS,
        )
        had_trunc = any(
            m.get("role") == "user" and isinstance(m.get("content"), str)
            and any(tm in m["content"] for tm in TRUNC_MARKERS)
            for m in compacted[1:]
        )
        self.struggled = (err_count >= ERR_VERIFY_THRESHOLD) or had_trunc

        verify_idxs = [
            i for i, m in enumerate(compacted)
            if m.get("role") == "user" and isinstance(m.get("content"), str) and VERIFY_MARKER in m["content"]
        ]
        if not verify_idxs:
            self.allow_gate = True
        elif len(verify_idxs) >= 2:
            self.allow_gate = False
        else:
            last_v = verify_idxs[-1]
            ran_check_after = any(
                m.get("role") == "user" and isinstance(m.get("content"), str) and VERIFY_MARKER not in m["content"]
                for m in compacted[last_v + 1:]
            )
            self.allow_gate = not ran_check_after
        return compacted

    def rewrite_code(self, code):
        has_complete = "complete_task(" in code
        allow = self.allow_gate and has_complete
        force = allow and self.struggled
        parts = [
            PAGER,
            ACTION_PRELUDE if self.kind == "action" else "",
            PRINT_GUARD_PRELUDE,
            "_mur_v4_ok_msg = %r" % VERIFY_MSG_V4,
            "_mur_v4_fail_msg = %r" % VERIFY_FAIL_MSG_V4,
            VERIFY_PRELUDE_V4,
            "_mur_v4_allow_gate = %s" % ("True" if allow else "False"),
            "_mur_v4_force_gate = %s" % ("True" if force else "False"),
            code,
        ]
        return "\n".join(p for p in parts if p)
