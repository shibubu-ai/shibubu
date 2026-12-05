"""前置きを持つ腕で、モデルに返る traceback の行番号を、モデルが書いたコードの行番号に戻す (SPEC: 腕の副作用を外す、末尾 _ln の版)。

前置きを足すと、例外の行番号が前置きの行数だけずれ、モデルに返る出力が基準 (plain) と変わって会話が分かれる。
_ln の版では、会話の履歴の中の traceback を書き直す:
  - モデルのコードの行 (前置きより後) は、行番号から前置きの行数を引く
  - 前置きの中の枠 (ランタイムの包み) は、枠ごと取り除く
モデルが書いたコードと、実行そのものは変えない。
"""
import re

FRAME = re.compile(r'  File "<python-input>", line (\d+), in ([^\n]*)\n((?:    [^\n]*\n)?)')


def fix_traceback(text, offset):
    if not offset or "<python-input>" not in text:
        return text
    def sub(m):
        n = int(m.group(1))
        if n <= offset:
            return ""
        return '  File "<python-input>", line %d, in %s\n%s' % (n - offset, m.group(2), m.group(3))
    return FRAME.sub(sub, text)


class LnMixin:
    """rewrite_code の前置きの行数を覚え、rewrite_messages で履歴の traceback を直す。"""
    _ln_offset = 0

    def rewrite_code(self, code):
        out = super().rewrite_code(code)
        if out.endswith(code):
            self._ln_offset = out[: len(out) - len(code)].count("\n")
        return out

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        first = True
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if first:
                    first = False
                    continue
                m["content"] = fix_traceback(m["content"], self._ln_offset)
        return messages
