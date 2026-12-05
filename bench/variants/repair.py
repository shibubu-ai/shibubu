"""W20: 失敗した手は、履歴を見ない「直す役」が直す (AppWorld)。

4B の記録では往復の約 2 割が実行の失敗 (名前の未定義、型の誤り、API の誤り)。失敗のたびに本体が長い履歴ごと読み直して直すより、
失敗したコード、例外、使った API の説明だけを見せた別の呼び出しに直させる (公開値: Qwen3-8B 学習なしで TGC 5.4 → 8.9%)。

足したもの (P14): 実行の結果が "Execution failed" のとき、本体には回さず、同じモデルを履歴なしで呼ぶ。
見せるのは 失敗したコード / 例外 (末尾) / コードに出てくる API の説明 (無い API ならそのアプリの API 名の一覧) だけ。
直したコードはそのまま実行に回る。本体の会話からは、直す役に回した「失敗したコードと例外」の組を外す (直った結果だけが残る)。
直す役は続けて REPAIR_MAX 回 (既定 2) まで。それでも失敗したら、最後の失敗を本体に見せる。
直す役の読み書きも往復として数える (費用を隠さない)。用事ごとの決め打ち、道具ごとの決め打ちはしない。
"""
import json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape, CODE

MAX = int(os.environ.get("REPAIR_MAX", "2"))
FAIL = "Execution failed"
SYSTEM = ("You fix one failed Python code block. It ran in a Python REPL inside AppWorld, where `apis.<app>.<api>(...)` calls app APIs. "
          "Variables from earlier blocks persist, but you cannot see them. Lines before the failing line already ran, so do not repeat "
          "actions that already succeeded. Reply with exactly one ```python code block that does what the failed code intended.")
CALL = re.compile(r"apis\.(\w+)\.(\w+)")


def _apidocs():
    d = os.path.join(os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld")), "data", "api_docs", "standard")
    return {f[:-5]: json.load(open(os.path.join(d, f))) for f in sorted(os.listdir(d)) if f.endswith(".json")}


def _brief(doc):
    ps = ["%s: %s%s%s" % (p["name"], p.get("type"), "" if p.get("required") else " = %r" % (p.get("default"),),
                          (" (" + p["description"] + ")") if p.get("description") else "") for p in doc.get("parameters", [])]
    ok = json.dumps((doc.get("response_schemas") or {}).get("success"))[:400]
    return "apis.%s.%s(%s)\n  %s\n  returns: %s" % (doc["app_name"], doc["api_name"], ", ".join(ps), doc.get("description", ""), ok)


def _code(text):
    m = CODE.search(text or "")
    return m.group(1).strip() if m else (text or "").strip()


class Variant(Shape):
    name = "repair"
    layer = "OS (失敗した手を、履歴を見ない直す役が直す)"
    about = "W20: 実行が失敗したら、失敗したコード・例外・API の説明だけを見せた別の呼び出しに直させ、本体には直った結果だけを戻す"

    # 直す役は別の枠 (slot 1) で読む。本体の枠 (slot 0) の使い回しを、直す役の短い依頼で上書きしないため
    engine_args = ["--parallel", "2", "--kv-unified"]

    def __init__(self, engine):
        super().__init__(engine)
        self._docs = _apidocs()
        self._sent = set()     # 直す役に回した失敗のコード
        self._depth = {}       # コード -> 何回目の直しで出てきたか
        self._pending = None   # 次の返事が直す役の何回目か

    def rewrite_code(self, code):
        if self._pending is not None:
            self._depth[code.strip()] = self._pending
            self._pending = None
        return code

    def rewrite_body(self, body):
        body["id_slot"] = 1 if self._pending is not None else 0
        return body

    def docs_for(self, code):
        out, seen = [], set()
        for app, api in CALL.findall(code):
            if (app, api) in seen:
                continue
            seen.add((app, api))
            if app not in self._docs:
                out.append("There is no app named %r. Apps: %s" % (app, ", ".join(self._docs)))
            elif api not in self._docs[app]:
                out.append("There is no API apis.%s.%s. APIs of %s: %s" % (app, api, app, ", ".join(self._docs[app])))
            else:
                out.append(_brief(self._docs[app][api]))
        return "\n\n".join(out)[:8000] or "(no apis.* calls found in the code)"

    def rewrite_messages(self, messages):
        last = messages[-1] if messages else {}
        prev = messages[-2] if len(messages) >= 2 else {}
        if last.get("role") == "user" and FAIL in (last.get("content") or "")[:40] and prev.get("role") == "assistant":
            code = _code(prev["content"])
            d = self._depth.get(code, 0)
            if d < MAX:
                self._sent.add(code)
                self._pending = d + 1
                err = last["content"].split(FAIL, 1)[1].lstrip(". ").removeprefix("Traceback:").strip().rstrip("`").strip()[-2000:]
                user = ("Failed code:\n```python\n%s\n```\n\nError:\n```\n%s\n```\n\nAPI documentation:\n%s\n\n"
                        "Reply with the fixed code block only." % (code, err, self.docs_for(code)))
                self._log(code, d + 1, err)
                return [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
        self._pending = None
        # 本体の会話から、直す役に回した失敗の組 (コードと例外) を外す
        out, i = [], 0
        while i < len(messages):
            m = messages[i]
            nxt = messages[i + 1] if i + 1 < len(messages) else None
            if (m.get("role") == "assistant" and nxt and nxt.get("role") == "user" and FAIL in (nxt.get("content") or "")[:40]
                    and _code(m["content"]) in self._sent):
                i += 2
                continue
            out.append(m)
            i += 1
        return out

    def _log(self, code, depth, err):
        if os.environ.get("REPAIR_LOG"):
            kind = (err.strip().splitlines() or [""])[-1].split(":")[0][:60]
            with open(os.environ["REPAIR_LOG"], "a") as f:
                f.write(json.dumps({"depth": depth, "error": kind, "code_chars": len(code)}) + "\n")
