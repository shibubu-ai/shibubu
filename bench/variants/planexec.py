"""先行手法 PlanExec (AppWorld 原典 2407.18901) を層だけで写した腕 (runner 40、baselines 箱 B)。

原典の PlanExec: 計画役が先に全体の計画を書き、実行役がそれに従って 1 手ずつ実行する。GPT-4o で ReAct より下 (44.6 対 48.8)、
弱いモデルほど大きく下 (LLaMA3 8.9 対 20.8)。

仕組み (codeonly と同じ代理): 用事ごとの最初の依頼 (最後の非 "Output:" の user が用事の文) の時だけ、同じモデルを
もう 1 回呼んで「コードは書かず、番号つきの計画だけ書け」と頼む。返ってきた計画を、その用事のすべての依頼で、
用事の文の末尾に「計画。1 往復に 1 手ずつ、この順で実行せよ」と足して渡す。指示文の本体・道具・文法は変えない。
計画の呼び出しは 1 用事 1 回、文脈は同じ。用事の中身はリポジトリに入れない。
"""
import json, os, sys, threading, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain

ASK = ("\n\nDo NOT write any code yet. First write a short numbered plan (at most 8 steps) for solving this task: "
       "which apps and APIs to look up and call, in what order, and what to check at the end. Output only the plan as a numbered list.")
FOLLOW = ("\n\nPlan (written by you before starting). Execute it one step per turn, in this order, writing code for only the "
          "current step each turn. Change the plan only if a step fails:\n")


def task_index(messages):
    for i in range(len(messages) - 1, -1, -1):
        m = messages[i]
        if m.get("role") == "user" and isinstance(m.get("content"), str) and not m["content"].lstrip().startswith("Output:"):
            return i
    return None


class Variant(Plain):
    name = "planexec"
    layer = "足場 (計画を先に書かせ、1 手ずつ実行。AppWorld 原典 PlanExec)"
    about = "AppWorld で、用事ごとに最初に同じモデルに計画だけ書かせ、その計画を末尾に足して 1 手ずつ実行させる"

    def __init__(self, engine):
        super().__init__(engine)
        self._srv = None
        self.plans = {}
        self.plan_log = os.environ.get("PLANEXEC_LOG")

    def appworld_base_url(self):
        if self._srv is None:
            upstream = self.e.url
            me = self

            def post(path, body):
                req = urllib.request.Request(upstream + path, data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=3600) as r:
                        return r.read(), r.status
                except urllib.error.HTTPError as e:
                    return e.read(), e.code

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if self.path.endswith("/chat/completions"):
                        msgs = body.get("messages", [])
                        i = task_index(msgs)
                        if i is not None:
                            key = msgs[i]["content"]
                            if key not in me.plans:
                                pm = [dict(m) for m in msgs[:i + 1]]
                                pm[i]["content"] = key.rstrip("\n") + ASK
                                pb = dict(body, messages=pm, max_tokens=512)
                                data, code = post(self.path, pb)
                                plan = ""
                                if code == 200:
                                    plan = (json.loads(data)["choices"][0]["message"].get("content") or "").strip()
                                me.plans[key] = plan
                                if me.plan_log:
                                    with open(me.plan_log, "a") as f:  # 用事の文は入れず、計画の長さだけ
                                        f.write(json.dumps({"plan_chars": len(plan)}) + "\n")
                            if me.plans[key]:
                                msgs[i] = dict(msgs[i], content=key.rstrip("\n") + FOLLOW + me.plans[key] + "\n\n")
                            body["messages"] = msgs
                    data, code = post(self.path, body)
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/v1" % self._srv.server_address[1]
