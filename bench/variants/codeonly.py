"""W3: 説明の文を書かせず、コードだけを書かせる (AppWorld)。

AppWorld の dev 2 件 (Qwen3.5-4B、CPU) では、モデルが書いた 2,216 トークンのうち 54% がコードの外の説明だった (SPEC 12 章)。
説明は実行されない。要るのはコードだけなので、言語 (文法) で「```python から ``` まで」しか書けないようにする。
説明を書くことでモデルが考えを整理している可能性もあるので、正しさ (TGC) が落ちるかどうかを見る。

仕組み: llama-server の OpenAI 互換の口の前に小さな代理を立てる。代理は届いた依頼に文法 (grammar) を足して渡すだけで、
指示文も会話も変えない (API の呼び出しを道具の側に書き込まない決まりも守る)。
"""
import json, os, sys, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain

# コードの塊 1 つだけ。中身は ``` を含まない任意の文字 (``改行 も閉じかけとみなして許さない。0.6B が ``改行 で抜けて説明を書き続けたため)
GRAMMAR = r'''root ::= "```python\n" body "```"
body ::= ( [^`] | "`" [^`] | "``" [^`\n] )*
'''


class Variant(Plain):
    name = "codeonly"
    layer = "言語 (文法で説明の文を書かせない)"
    stage = "W3"
    about = "AppWorld の ReAct コードエージェントの返事を、文法で ```python ... ``` の 1 塊だけにする (W3)"

    def __init__(self, engine):
        super().__init__(engine)
        self._srv = None

    def appworld_base_url(self):
        if self._srv is None:
            upstream = self.e.url

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path.endswith("/chat/completions"):
                        body["grammar"] = GRAMMAR
                    req = urllib.request.Request(upstream + self.path, data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=3600) as r:
                            data, code = r.read(), r.status
                    except urllib.error.HTTPError as e:
                        data, code = e.read(), e.code
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/v1" % self._srv.server_address[1]
