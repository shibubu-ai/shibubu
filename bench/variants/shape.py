"""R4 + W4: 道具の結果はモデルに通さず、OS が値として持つ。モデルには形だけを見せる (AppWorld)。

AppWorld の ReAct コードエージェントは、API の結果を print して、出てきた文字を全部読む。
大きな一覧 (メール 50 通、曲 200 曲) は、読むのに時間がかかり、文脈からあふれ、小さいモデルは途中で見失う。
結果はもう Python の値として手元にあるのだから、文字にして読ませる手順は要らない。要るのは「何がどれだけあるか」だけ。

仕組み (llama-server の OpenAI 互換の口の前に立てる代理):
  1. モデルが書いたコードの print(x) を、OS の関数 __mur_show(x) に置き換えてから実行に回す
  2. __mur_show は、x が小さければそのまま print する。大きければ OUT という一覧に値をしまい、
     「list、37 件、各要素は dict でキーは id, title, ...、全部は OUT[3] にある」と、最初の 3 件の中身と、取り出し方の例 1 行を print する
     (最初の版は形と最初の 1 件だけで、4B が先へ進めなかった。SPEC 12.9 の直し)
  3. モデルは続きのコードで OUT[3] を使える (1 回の意図から、値を読まずに複数の手を書ける)
  4. 会話の履歴には、モデルが書いたままのコードを戻す (置き換えた形はモデルに見せない)
指示文も道具も変えない。API の呼び出しを足すこともしない (AppWorld の決まり)。
"""
import ast, json, os, re, sys, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain

LIMIT = int(os.environ.get("SHAPE_LIMIT", "1000"))  # これより長い結果は形だけ見せる (文字数)

PRELUDE = '''
try:
    OUT
except NameError:
    OUT = []
    def __mur_shape(v, depth=0):
        if isinstance(v, dict):
            ks = list(v)
            return "dict with %d keys: %s" % (len(ks), ", ".join(map(str, ks[:20])) + (", ..." if len(ks) > 20 else ""))
        if isinstance(v, (list, tuple)):
            s = "%s of %d items" % (type(v).__name__, len(v))
            if v and depth == 0:
                s += "; each item is " + __mur_shape(v[0], 1)
            return s
        return type(v).__name__
    def __mur_show(*a, **k):
        if len(a) == 1 and not k and len(str(a[0])) > __LIMIT__ and isinstance(a[0], (list, tuple, dict)):
            OUT.append(a[0]); v = a[0]
            i = len(OUT) - 1
            msg = "[%s. The full value is stored in OUT[%d]; use it in code instead of printing it all.]" % (__mur_shape(v), i)
            if isinstance(v, (list, tuple)) and v:
                for j, item in enumerate(v[:3]):
                    msg += "\\nItem %d: %s" % (j, str(item)[:300])
                if isinstance(v[0], dict) and v[0]:
                    k0 = list(v[0])[0]
                    msg += "\\nExample: [x[%r] for x in OUT[%d]]" % (k0, i)
                else:
                    msg += "\\nExample: for x in OUT[%d]: ..." % i
            elif isinstance(v, dict):
                msg += "\\nPreview: " + str(v)[:600]
                msg += "\\nExample: OUT[%d][%r]" % (i, list(v)[0]) if v else ""
            print(msg)
        else:
            print(*a, **k)

'''.replace("__LIMIT__", str(LIMIT))


class _Print(ast.NodeTransformer):
    def visit_Call(self, node):
        self.generic_visit(node)
        if isinstance(node.func, ast.Name) and node.func.id == "print":
            node.func = ast.Name(id="__mur_show", ctx=ast.Load())
        return node


def transform(code):
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return code  # 壊れたコードはそのまま実行に回す (エラーはモデルが見る)
    return PRELUDE.strip() + "\n" + ast.unparse(_Print().visit(tree))


CODE = re.compile(r"```python\n(.*?)```", re.S)


class Variant(Plain):
    name = "shape"
    layer = "OS (結果を値として持ち、形だけ見せる)"
    about = "AppWorld で、大きな結果は OS が OUT[i] に値として持ち、モデルには形と最初の 1 件だけ見せる (R4 + W4)"

    def __init__(self, engine):
        super().__init__(engine)
        self._srv = None

    def rewrite_code(self, code):
        """モデルが書いたコードを、実行に回す前に OS が書き換える。"""
        return transform(code)

    FENCE = "python"   # モデルが書く塊の名前。実行側には常に python の塊にして渡す
    RETRY_MAX = 0      # 書いた形が壊れているとき (check が理由を返すとき) の書き直しの上限

    def check(self, text):
        """書いた返事の形が壊れていれば理由 (文字列) を返す。既定は何も見ない。"""
        return None

    def feedback(self, err):
        return "The code block could not be run: %s. Reply with the corrected code block only." % err

    def reply_done(self, tries, first_err, final_err):
        pass

    def no_code(self, text):
        """FENCE の塊が無い返事の書き換え。既定は何もしない。"""
        return text

    def rewrite_messages(self, messages):
        """モデルに渡す前の会話を書き換える (指示文に 1 行足すなど)。既定は何もしない。"""
        return messages

    def rewrite_body(self, body):
        """会話を書き換えたあとの依頼そのものを書き換える (使う枠を変えるなど)。既定は何もしない。"""
        return body

    def appworld_base_url(self):
        if self._srv is None:
            upstream = self.e.url
            me = self
            back = {}  # 置き換えたあとの返事 -> モデルが書いたままの返事

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    chat = self.path.endswith("/chat/completions")
                    if chat:
                        for m in body.get("messages", []):
                            if m.get("role") == "assistant" and isinstance(m.get("content"), str):
                                for k, v in back.items():
                                    if m["content"].startswith(k):
                                        m["content"] = v + m["content"][len(k):]
                                        break
                        body["messages"] = me.rewrite_messages(body.get("messages", []))
                        body = me.rewrite_body(body)
                    req = urllib.request.Request(upstream + self.path, data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=3600) as r:
                            data, code = r.read(), r.status
                    except urllib.error.HTTPError as e:
                        data, code = e.read(), e.code
                    if chat and code == 200:
                        out = json.loads(data)
                        msg = out["choices"][0]["message"]
                        text = msg.get("content") or ""
                        # 書いた形が壊れていたら、同じ会話に失敗の理由を足して書き直させる (最大 RETRY_MAX 回。既定は 0 で何もしない)
                        tries, first_err, err = 0, None, None
                        while True:
                            err = me.check(text) if me.RETRY_MAX else None
                            if first_err is None and err:
                                first_err = err
                            if not err or tries >= me.RETRY_MAX:
                                break
                            tries += 1
                            b2 = dict(body)
                            b2["messages"] = list(body["messages"]) + [{"role": "assistant", "content": text},
                                                                       {"role": "user", "content": me.feedback(err)}]
                            req2 = urllib.request.Request(upstream + self.path, data=json.dumps(b2).encode(),
                                                          headers={"Content-Type": "application/json"})
                            try:
                                with urllib.request.urlopen(req2, timeout=3600) as r2:
                                    o2 = json.loads(r2.read())
                            except urllib.error.HTTPError:
                                break
                            for key in ("usage", "timings"):
                                for kk, vv in (o2.get(key) or {}).items():
                                    if isinstance(vv, (int, float)) and kk in ("prompt_tokens", "completion_tokens", "total_tokens",
                                                                               "prompt_n", "predicted_n", "prompt_ms", "predicted_ms"):
                                        out.setdefault(key, {})[kk] = (out.get(key) or {}).get(kk, 0) + vv
                            msg = o2["choices"][0]["message"]; out["choices"][0] = o2["choices"][0] | {"message": msg}
                            text = msg.get("content") or ""
                        if me.RETRY_MAX:
                            me.reply_done(tries, first_err, err)
                        m = re.search(r"```%s\n(.*?)```" % me.FENCE, text, re.S)
                        if m:
                            new = text[:m.start()] + "```python\n" + me.rewrite_code(m.group(1)) + "\n```"
                            back[new] = text[:m.end()]  # 実行側が履歴に残すのはコードの塊の終わりまで
                            msg["content"] = new + text[m.end():]
                        else:
                            msg["content"] = me.no_code(text)
                        data = json.dumps(out).encode()
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/v1" % self._srv.server_address[1]
