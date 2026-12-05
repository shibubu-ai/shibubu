"""E13 段 3 の腕 B2: 段 2 の腕 B (pager_h23_isa) に「規則の不足」を直した形。

段 2 では、4B が `eval import datetime` の次に Python の代入 (`NAME = ...`) を書き、`set` を使わず変換に失敗した (一発目の失敗 60 件のうち 41 件)。
原因の候補は、指示文の手本が import を `eval import ...` と見せていたことと、規則に import の命令が無かったこと。
腕 B2: (1) import / from の命令を足し、手本も `import datetime` の形で見せる。(2) 「代入は必ず set VAR EXPR。VAR = EXPR とは書かない」を規則に足す。
変換器は同じ (isa.py。import の行を通すだけ足した)。書き直しは A・B と同じ最大 2 回。
"""
import os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "e13"))
import pager_h23_isa as B
from isa import py_to_isa

NOTE2 = ("\n\nNote from the runtime: in this environment you do not write Python. Write each program as a list of instructions, "
         "one instruction per line, inside ONE ```isa block (not a ```python block). The runtime translates it and runs it. "
         "Variables persist between turns. The examples above are written in this form. Instructions:\n"
         "import MODULE / from MODULE import NAME   (import a Python module, e.g. import datetime)\n"
         "call VAR APP.API key=value key=value   (call an API and store the result in VAR; use _ as VAR to discard the result; write every text value in quotes, like key='text')\n"
         "set VAR EXPR   (assign a Python expression to VAR. Every assignment is a set line: write set x 5, never x = 5)\n"
         "eval EXPR   (evaluate a Python expression, e.g. eval print(VAR))\n"
         "for V in EXPR / while COND / if COND / elif COND / else   (each for, while and if block is closed by its own line: end; no indentation)\n"
         "break, continue, pass, ret EXPR")


def _demo(m):
    try:
        return "```isa\n" + py_to_isa(m.group(1), imports=True) + "\n```"
    except SyntaxError:
        return m.group(0)


class Variant(B.Variant):
    name = "pager_h23_isa2"
    layer = "言語 (pager_h23 + アセンブリ風。import の命令と set の念押しを足した規則)"
    about = "E13 段 3 の腕 B2: 段 2 の B に import の命令と『代入は必ず set』の規則を足す"
    NOTE = NOTE2

    def rewrite_messages(self, messages):
        # 親の処理 (手本の書き換え・注記) を、B2 の変換と注記で行う
        messages = super(B.Variant, self).rewrite_messages(messages)  # pager_h23 の書き換えだけ
        for m in messages:
            if isinstance(m.get("content"), str) and m.get("role") in ("user", "assistant") and "```python" in m["content"]:
                m["content"] = B.PY.sub(_demo, m["content"])
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if self.NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + self.NOTE + "\n\n"
                break
        return messages
