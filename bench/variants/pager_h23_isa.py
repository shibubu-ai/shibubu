"""E13 段 2 の腕 B: pager_h23 に、モデルがアセンブリ風 (1 行 1 命令、規則は experiments/e13/isa.py) で書き、ランタイムが Python に直して実行する形を重ねる。

- 指示文の手本 (```python の塊) は、同じ規則 (py_to_isa) で ```isa の塊に直してモデルに見せる。指示文に、形の説明を 1 つ足す。
- モデルの返事の ```isa の塊を isa_to_py で Python にして実行に回す。会話の履歴には、モデルが書いたままの ISA 風を戻す (shape の仕組み)。
- 直せない (変換に失敗した) ときは、理由 (種類と行番号) を足して書き直させる (最大 2 回。腕 A の構文エラーの書き直しと同じ回数)。
  それでも直らなければ SyntaxError を起こすコードを実行に回し、モデルは通常の往復で見る。
- ```python の塊で書かれたときは、実行せず、同じ形で書き直させる (Python のまま通さない)。
返事の記録は腕 A と同じ形 (E13_LOG)。
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "..", "experiments", "e13"))
from pager_h23 import Variant as H23
from isa import py_to_isa, try_isa_to_py

NOTE = ("\n\nNote from the runtime: in this environment you do not write Python. Write each program as a list of instructions, "
        "one instruction per line, inside ONE ```isa block (not a ```python block). The runtime translates it and runs it. "
        "Variables persist between turns. The examples above are written in this form. Instructions:\n"
        "call VAR APP.API key=value key=value   (call an API and store the result in VAR; use _ as VAR to discard the result)\n"
        "set VAR EXPR   (assign a Python expression to VAR)\n"
        "eval EXPR   (evaluate a Python expression, e.g. eval print(VAR))\n"
        "for V in EXPR / while COND / if COND / elif COND / else   (each for, while and if block is closed by its own line: end; no indentation)\n"
        "break, continue, pass, ret EXPR")
ISA = re.compile(r"```isa\n(.*?)```", re.S)
PY = re.compile(r"```python\n(.*?)```", re.S)


def _demo(m):
    try:
        return "```isa\n" + py_to_isa(m.group(1)) + "\n```"
    except SyntaxError:
        return m.group(0)


class Variant(H23):
    name = "pager_h23_isa"
    layer = "言語 (pager_h23 + アセンブリ風で書き、ランタイムが Python に直す)"
    about = "E13 段 2 の腕 B: モデルが 1 行 1 命令の形で書き、規則的に Python に直して実行する (書き直し最大 2 回)"
    FENCE = "isa"
    RETRY_MAX = int(os.environ.get("E13_RETRY", "2"))

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        for m in messages:
            if isinstance(m.get("content"), str) and m.get("role") in ("user", "assistant") and "```python" in m["content"]:
                m["content"] = PY.sub(_demo, m["content"])
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                if NOTE not in m["content"]:
                    m["content"] = m["content"].rstrip() + NOTE + "\n\n"
                break
        return messages

    def check(self, text):
        m = ISA.search(text)
        if not m:
            if PY.search(text):
                return "wrong block type: write the program in an ```isa block, not a ```python block"
            if "```isa\n" in text:
                return "the ```isa block is not closed"
            return None
        _, err = try_isa_to_py(m.group(1))
        if err and os.environ.get("E13_DEBUG"):  # 失敗した ISA の文 (用事の中身を含みうる。共有やリポジトリには置かない、箱の中だけ)
            with open(os.environ["E13_DEBUG"], "a") as f:
                f.write("=== %s\n%s\n" % (err, m.group(1)))
        return err

    def feedback(self, err):
        return "The ```isa block could not be translated: %s. Reply with the corrected ```isa block only." % err

    def rewrite_code(self, code):
        py, err = try_isa_to_py(code)
        if err:
            py = "raise SyntaxError(%r)" % ("the isa block could not be translated: " + err)
        return super().rewrite_code(py)

    def no_code(self, text):
        # ISA の塊が無い返事。python の塊や閉じていない塊は実行させない (Python のまま通さない)
        m = PY.search(text)
        if m:
            return text[:m.start()] + "```python\nraise SyntaxError('write the program in an isa block')\n```" + text[m.end():]
        if "```isa\n" in text:
            i = text.index("```isa\n")
            return text[:i] + "```python\nraise SyntaxError('the isa block is not closed')\n```"
        return text

    def reply_done(self, tries, first_err, final_err):
        if os.environ.get("E13_LOG"):
            with open(os.environ["E13_LOG"], "a") as f:
                f.write(json.dumps(dict(arm=self.name, first_fail=bool(first_err), kind=re.sub(r"[\d']+", "#", first_err or "")[:50],
                                        retries=tries, final_fail=bool(final_err))) + "\n")
