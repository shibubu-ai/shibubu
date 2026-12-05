"""H20d (spec 2 の指定、2026-12-01): くり返しを、文を返すのではなく道のりを変えて切る。

モデルの返事のコードの塊が、会話の中の前の 2 回と同じ (空白を除いて同じ) なら、
  1. 会話を、その塊の 1 回目の直前まで巻き戻す (その間の往復は、以後の依頼の文脈から消す)。
  2. その 1 往復だけ温度 0.7 で書き直させる。また同じ塊なら種を変えて最大 3 回。
  3. 3 回とも同じなら、元の返事をそのまま返して次の往復へ進め、記録だけ残す。
AppWorld の世界の状態は戻さない (くり返していた塊は既に 2 回実行されている)。
元の腕の代理 (Shape の appworld_base_url) の手前にもう 1 つ代理を置くので、どの腕にも重ねられる。
記録 (H20D_LOG、既定 ~/w/aw-out/h20d.jsonl) には、用事の文面は書かず、往復の位置と回数だけ書く。
"""
import hashlib, json, os, re, threading, urllib.request, urllib.error
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

CODE = re.compile(r"```python\n(.*?)```", re.S)
TEMP, TRIES = 0.7, 3


def _code(text):
    m = CODE.search(text or "")
    return " ".join(m.group(1).split()) if m else None


def wrap(base_cls, name):
    class V(base_cls):
        def appworld_base_url(self):
            inner = base_cls.appworld_base_url(self)
            me = self
            state = {"first": None, "drop": set(), "rewinds": 0}
            log = os.environ.get("H20D_LOG", os.path.expanduser("~/w/aw-out/h20d.jsonl"))

            def post(body):
                req = urllib.request.Request(inner + "/chat/completions", data=json.dumps(body).encode(),
                                             headers={"Content-Type": "application/json"})
                try:
                    with urllib.request.urlopen(req, timeout=3600) as r:
                        return r.read(), r.status
                except urllib.error.HTTPError as e:
                    return e.read(), e.code

            def note(**k):  # 置き場が無いと代理が落ち、モデルの台が切れたように見える (runner 8、2026-12-01)
                os.makedirs(os.path.dirname(log) or ".", exist_ok=True)
                with open(log, "a") as f:
                    f.write(json.dumps(k) + "\n")

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    if not self.path.endswith("/chat/completions"):
                        data, code = post(body)
                    else:
                        msgs = body.get("messages", [])
                        first = next((m.get("content") for m in msgs if m.get("role") == "user"), None)
                        if first != state["first"]:      # 新しい用事
                            state["first"], state["drop"], state["rewinds"] = first, set(), 0
                        keep = [j for j in range(len(msgs)) if j not in state["drop"]]   # 内容ではなく位置で落とす (同じ文面の別の発言まで消すと並びが壊れて 400 になった)
                        raw = msgs
                        msgs = [raw[j] for j in keep]
                        body["messages"] = msgs
                        data, code = post(body)
                        if code != 200:   # 400 などで止まる件の手がかり (本文には用事の文面が入りうるので、型と長さだけ記録する)
                            try:
                                err = json.loads(data).get("error", {})
                            except Exception:
                                err = {}
                            note(event="http_error", code=code, err_type=err.get("type"), err_msg=str(err.get("message", ""))[:200],
                                 roles="".join(m.get("role", "?")[0] for m in msgs), n_msgs=len(msgs), dropped=len(state["drop"]),
                                 lens=[len(m["content"]) if isinstance(m.get("content"), str) else -1 for m in msgs][-6:])
                        if code == 200:
                            out = json.loads(data)
                            c = _code(out["choices"][0]["message"].get("content"))
                            idx = [i for i, m in enumerate(msgs) if m.get("role") == "assistant" and _code(m.get("content")) == c] if c else []
                            if len(idx) >= 2:
                                i = idx[0]
                                turn = sum(1 for m in msgs if m.get("role") == "assistant")
                                done = False
                                for t in range(TRIES):
                                    if (body.get("temperature") or 0) > 0:   # 種を変えて並べる回: 用事の種 + 巻き戻しの回数 (+ 書き直しのやり直しごとに 1000)
                                        sd = int(body.get("seed", 0)) + state["rewinds"] + 1 + 1000 * t
                                    else:                                    # 温度 0 の回: 前の回と同じ種
                                        sd = 1000 + t
                                    b2 = dict(body, messages=msgs[:i], temperature=TEMP, seed=sd)
                                    d2, c2 = post(b2)
                                    if c2 != 200:
                                        continue
                                    o2 = json.loads(d2)
                                    if _code(o2["choices"][0]["message"].get("content")) != c:
                                        state["drop"].update(keep[i:])
                                        data = d2
                                        state["rewinds"] += 1
                                        note(event="rewound", task=hashlib.md5((state["first"] or "").encode()).hexdigest()[:8], turn=turn, back_to_assistant=sum(1 for m in msgs[:i] if m.get("role") == "assistant"),
                                             dropped=len(msgs) - i, tries=t + 1)
                                        done = True
                                        break
                                if not done:
                                    note(event="gave_up", task=hashlib.md5((state["first"] or "").encode()).hexdigest()[:8], turn=turn, n_msgs=len(msgs), tries=TRIES)
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=srv.serve_forever, daemon=True).start()
            return "http://127.0.0.1:%d/v1" % srv.server_address[1]
    V.name = name
    V.layer = getattr(base_cls, "layer", "") + " + OS (同じ塊の 3 回目で会話を 1 回目の前に巻き戻し、温度 0.7 で書き直す、H20d)"
    V.about = getattr(base_cls, "about", "") + " に H20d を重ねる"
    return V
