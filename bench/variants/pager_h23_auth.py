"""pager_h23 + pager_auth (spec 2 の頼み、2026-12-01 20:14Z、runner 2)。

H23 の門 (やる用事なら complete_task の答えを外す) はそのまま、pager_auth の部分 (OS がログインして access_token を差し込む) を足す。
重ね順は、めくる → 認証 → H23 の前置き。H23 の前置きは最後の __getattr__ を包むだけなので、認証の包みはそのまま残る。
"""
import os, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager import PAGER
from pager_h23 import Variant as H23, ACTION_PRELUDE
from pager_auth import AUTH, NOTE as AUTH_NOTE


class Variant(H23):
    name = "pager_h23_auth"
    layer = "言語 (めくる + 答えの形) + OS (認証を持つ)"
    about = "pager_h23 に、OS がログインを済ませ access_token を差し込む形 (pager_auth) を重ねる"

    def rewrite_code(self, code):
        pre = PAGER + "\n" + AUTH + ("\n" + ACTION_PRELUDE if self.kind == "action" else "")
        return pre + "\n" + code

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if AUTH_NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + AUTH_NOTE + "\n\n"
                break
        return messages
