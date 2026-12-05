"""先行者の足場 3 役 (Three Roles, One Model, 2604.11465) を、同じ 4B で 3 回呼ぶ形に写した腕 (AppWorld)。

役: 主役 (今までどおり、返事を書く) / 要約役 (会話が長くなったら間を縮める) / 訂正役 (行動を実行する前に止める)。
全部同じ重みを同じ llama-server で呼ぶ。指示文の中身も道具も変えない (API 呼び出しを道具の側に書き込まない決まり)。
訂正役への指示は「一般的な見直しの観点」だけで、用事ごと・API ごとの決め打ちは書かない。

- 要約役: 会話の文字数が THREEROLES_SUM_CHARS (既定 24,000) を超えたら、先頭 26 通と末尾 6 通を残し、間を要約に置き換えてから主役を呼ぶ。
  要約には、トークンと資格情報 (パスワード、access_token、id) は原文のまま残すよう頼む。間の要約は同じ中身なら使い回す。
- 訂正役: 主役の返事に ```python の塊があれば、実行の前にもう 1 回呼び、「そのまま実行してよいか」を見せる。
  直すなら新しいコードの塊を返させ、返事の塊をそれに差し替える (会話の履歴にも差し替えた形が残る)。OK なら何も変えない。
数える: 代理が呼んだ回数と時間を threeroles_stats に積み、終了時に標準エラーへ出す。
"""
import hashlib, json, os, re, sys, threading, time, urllib.request
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain

SUM_CHARS = int(os.environ.get("THREEROLES_SUM_CHARS", "24000"))
HEAD, TAIL = 26, 6
CODE = re.compile(r"```python\n(.*?)```", re.S)

SUM_PROMPT = ("You summarize the middle part of an agent's working transcript so the agent can keep working. "
              "Keep every access token, password, credential, id, and exact value that appears, copied verbatim. "
              "State what has been done, what each API call returned (briefly), and any errors. Do not invent anything. "
              "Be concise (under 300 words).")

FIX_PROMPT = ("You are a careful reviewer for a coding agent that writes one Python code block per step to complete a task "
              "using app APIs. Before the agent's next code block is run, check it against the conversation so far. "
              "Look for: using something that has not been defined or obtained yet (such as a credential or token), "
              "calling an API or parameter that was not confirmed to exist, using values that were not actually seen, "
              "doing more or less than the task asks, and mistakes in the plan. "
              "If the code is fine to run as is, reply with exactly: OK\n"
              "If it should change, reply with only one corrected ```python block and nothing else.")

stats = {"main": 0, "sum": 0, "fix": 0, "fix_changed": 0, "main_s": 0.0, "sum_s": 0.0, "fix_s": 0.0}


def _chars(messages):
    return sum(len(m["content"]) for m in messages if isinstance(m.get("content"), str))


class Variant(Plain):
    name = "threeroles"
    layer = "足場 (要約役と訂正役を同じ 4B で呼ぶ、先行者 2604.11465)"
    about = "AppWorld で、会話が長いときは間を要約し、返事のコードは実行前に訂正役が見直す (先行者の 3 役、同じ 4B)"

    def __init__(self, engine):
        super().__init__(engine)
        self._srv = None
        self._sumcache = {}

    def _call(self, upstream, messages, max_tokens, seed):
        body = {"messages": messages, "temperature": 0, "seed": seed, "max_tokens": max_tokens}
        req = urllib.request.Request(upstream + "/v1/chat/completions", data=json.dumps(body).encode(),
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())["choices"][0]["message"].get("content") or ""

    def summarize(self, upstream, messages):
        if _chars(messages) <= SUM_CHARS or len(messages) <= HEAD + TAIL + 1:
            return messages
        head, mid, tail = messages[:HEAD], messages[HEAD:-TAIL], messages[-TAIL:]
        text = "\n\n".join("[%s]\n%s" % (m.get("role"), m.get("content") if isinstance(m.get("content"), str) else "") for m in mid)
        key = hashlib.md5(text.encode()).hexdigest()
        if key not in self._sumcache:
            t = time.time()
            self._sumcache[key] = self._call(upstream, [{"role": "system", "content": SUM_PROMPT},
                                                        {"role": "user", "content": text[:60000]}], 700, 100)
            stats["sum"] += 1
            stats["sum_s"] += time.time() - t
        note = {"role": "user", "content": "[Summary of earlier steps, copied values are exact]\n" + self._sumcache[key]}
        return head + [note] + tail

    def fix(self, upstream, messages, reply):
        m = CODE.search(reply)
        if not m:
            return reply
        ctx = messages[:2] + messages[-4:] if len(messages) > 6 else messages
        text = "\n\n".join("[%s]\n%s" % (x.get("role"), (x.get("content") or "")[:6000]) for x in ctx)
        user = text + "\n\n[Proposed next code block]\n```python\n" + m.group(1) + "```"
        t = time.time()
        out = self._call(upstream, [{"role": "system", "content": FIX_PROMPT}, {"role": "user", "content": user}], 1024, 100)
        stats["fix"] += 1
        stats["fix_s"] += time.time() - t
        fixed = CODE.search(out)
        if out.strip().upper().startswith("OK") or not fixed or fixed.group(1).strip() == m.group(1).strip():
            return reply
        stats["fix_changed"] += 1
        return reply[:m.start()] + "```python\n" + fixed.group(1) + "```" + reply[m.end():]

    def appworld_base_url(self):
        if self._srv is None:
            upstream, me = self.e.url, self

            class H(BaseHTTPRequestHandler):
                def log_message(self, *a):
                    pass

                def do_POST(self):
                    body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                    chat = self.path.endswith("/chat/completions")
                    if chat:
                        body["messages"] = me.summarize(upstream, body.get("messages", []))
                    t = time.time()
                    req = urllib.request.Request(upstream + self.path, data=json.dumps(body).encode(),
                                                 headers={"Content-Type": "application/json"})
                    try:
                        with urllib.request.urlopen(req, timeout=3600) as r:
                            data, code = r.read(), r.status
                    except urllib.error.HTTPError as e:
                        data, code = e.read(), e.code
                    if chat and code == 200:
                        stats["main"] += 1
                        stats["main_s"] += time.time() - t
                        out = json.loads(data)
                        msg = out["choices"][0]["message"]
                        new = me.fix(upstream, body["messages"], msg.get("content") or "")
                        if new != msg.get("content"):
                            msg["content"] = new
                            data = json.dumps(out).encode()
                        sys.stderr.write("threeroles %s\n" % json.dumps(stats))
                    self.send_response(code)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)

            self._srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
            threading.Thread(target=self._srv.serve_forever, daemon=True).start()
        return "http://127.0.0.1:%d/v1" % self._srv.server_address[1]
