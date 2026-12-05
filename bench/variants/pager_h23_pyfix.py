"""E13 段 2 の腕 A: pager_h23 に「構文エラーの書き直し (最大 2 回)」を足したもの。腕 B (pager_h23_isa) と書き直しの回数をそろえるための対。

モデルが書いた ```python の塊が ast で読めないとき、同じ会話に理由 (種類と行番号) を足して書き直させる。実行の失敗 (例外) は今まで通り本体の往復に回す。
返事の記録 (E13_LOG があれば 1 返事 1 行の数字だけ): first_fail、kind、retries、final_fail。
"""
import ast, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23


class Variant(H23):
    name = "pager_h23_pyfix"
    layer = "言語 (pager_h23 + 構文エラーの書き直し)"
    about = "E13 段 2 の腕 A: pager_h23 に、構文エラーの書き直し (最大 2 回) を足した対照"
    RETRY_MAX = int(os.environ.get("E13_RETRY", "2"))

    def check(self, text):
        m = re.search(r"```python\n(.*?)```", text, re.S)
        if not m:
            return None
        try:
            ast.parse(m.group(1))
        except SyntaxError as e:
            return "SyntaxError: %s (line %s)" % (e.msg, e.lineno)
        return None

    def reply_done(self, tries, first_err, final_err):
        if os.environ.get("E13_LOG"):
            with open(os.environ["E13_LOG"], "a") as f:
                f.write(json.dumps(dict(arm=self.name, first_fail=bool(first_err), kind=re.sub(r"[\d']+", "#", first_err or "")[:50],
                                        retries=tries, final_fail=bool(final_err))) + "\n")
