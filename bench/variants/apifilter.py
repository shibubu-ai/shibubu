"""R11: 道具の説明を、仕事に要るものだけ見せる (AppWorld)。

AppWorld では、新しく読む量の約 33% が API の説明 (api_docs の show_api_descriptions や show_api_doc の出力) だった (SPEC 12.1)。
4B は 9 つのアプリ、457 の API の中から、自分で説明を読んで探す。探す手順は用事を終えるのに要るが、全部を読む必要はない。

足したもの (P14): 用事の最初に 1 回だけ、モデル自身に「この用事で使うアプリ」を名前の選択肢から最大 3 つ選ばせ
(文法でアプリ名だけに縛る。番号ではなく名前)、そのアプリの API の名前の一覧を、用事の発言の後ろに 1 回だけ足す。
固定の前置き (指示文と手本) は変えないので、前置きの使い回しは壊れない。用事ごとの決め打ちはしない。
選んだアプリは R11_LOG (既定は書かない) に用事の鍵つきで書き、あとで外れた件数を数える。
"""
import hashlib, json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape

SKIP = {"api_docs", "supervisor"}


def _apps():
    d = os.path.join(os.environ.get("BENCH_APPWORLD_DIR", os.path.expanduser("~/w/appworld")), "data", "api_docs", "standard")
    out = {}
    for f in sorted(os.listdir(d)):
        if f.endswith(".json") and f[:-5] not in SKIP:
            out[f[:-5]] = sorted(json.load(open(os.path.join(d, f))))
    return out


def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


class Variant(Shape):
    name = "apifilter"
    layer = "OS (道具の説明を、仕事に要るものだけ見せる)"
    about = "R11: 用事の最初にモデルに使うアプリを名前で最大 3 つ選ばせ、その API の名前だけを用事の後ろに 1 回足す"

    def __init__(self, engine):
        super().__init__(engine)
        self._apps = _apps()
        self._pick = {}

    def rewrite_code(self, code):
        return code

    def rewrite_messages(self, messages):
        users = [i for i, m in enumerate(messages) if m.get("role") == "user"]
        task_idx = [i for i in users if "Task:" in (messages[i].get("content") or "")]
        if not task_idx:
            return messages
        ti = task_idx[-1]
        key = hashlib.sha1(messages[ti]["content"].encode()).hexdigest()
        if key not in self._pick:
            names = list(self._apps)
            app = "(" + " | ".join(_lit(n) for n in names) + ")"
            q = ("Before you start: which apps will this task need? Choose up to 3 from: " + ", ".join(names) +
                 ". Reply with app names separated by commas.")
            body = {"messages": messages[:ti + 1] + [{"role": "user", "content": q}], "max_tokens": 24, "temperature": 0,
                    "grammar": "root ::= %s (\", \" %s)? (\", \" %s)?" % (app, app, app)}
            req = urllib.request.Request(self.e.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    txt = json.loads(r.read())["choices"][0]["message"]["content"]
                picked = [a.strip() for a in txt.split(",") if a.strip() in self._apps]
            except Exception:
                picked = []
            self._pick[key] = list(dict.fromkeys(picked))
            if os.environ.get("R11_LOG"):
                with open(os.environ["R11_LOG"], "a") as f:
                    f.write(json.dumps({"key": key, "apps": self._pick[key]}) + "\n")
        picked = self._pick[key]
        if picked:
            note = ("\n\nRuntime hint: this task most likely needs these apps. Their API names (use apis.api_docs.show_api_doc "
                    "for details):\n" + "\n".join("%s: %s" % (a, ", ".join(self._apps[a])) for a in picked))
            if note not in messages[ti]["content"]:
                messages[ti]["content"] = messages[ti]["content"].rstrip() + note + "\n\n"
        return messages
