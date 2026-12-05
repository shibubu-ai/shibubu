"""R2: 往復ごとに「前の往復で自分が書いた分」を読み直しているかを、モデルの出来に左右されない形で確かめる。
llama-server を立てておく (--jinja、--parallel 1)。   python3 r2_reread.py [PORT]

同じ 5 往復の会話 (毎回 read_file を 1 回呼び、結果は 40 行) を 2 通りで流す:
  chat: 今のやり方。毎往復、会話全体を chat の枠 (Jinja) で組み直して送る。
  append: 書いたもの・結果を、前の文字列の後ろに足していくだけ (KV の持ち主が会話を組み直さない)。
モデルが書く部分は、決まった文字列を「書いたことにする」(cache に入れるため n_predict=0 で読ませる)。
数えるのは、各往復で新しく読んだトークン (timings.prompt_n)。"""
import json, sys, urllib.request

URL = "http://127.0.0.1:%s" % (sys.argv[1] if len(sys.argv) > 1 else "8299")


def post(p, b):
    r = urllib.request.Request(URL + p, data=json.dumps(b).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r).read())


TOOLS = [{"type": "function", "function": {"name": "read_file", "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
KW = {"chat_template_kwargs": {"enable_thinking": False}}
result = lambda i: "\n".join("key%d_%d = %d" % (i, j, j * 7) for j in range(40))
call = lambda i: '<tool_call>\n{"name": "read_file", "arguments": {"path": "/etc/f%d.conf"}}\n</tool_call>' % i
ntok = lambda s: len(post("/tokenize", {"content": s})["tokens"])


def read(prompt):
    return post("/completion", {"prompt": prompt, "n_predict": 0, "cache_prompt": True})["timings"]["prompt_n"]


def chat():
    msgs = [{"role": "user", "content": "Read /etc/f0.conf ... /etc/f4.conf one at a time."}]
    out = []
    for t in range(5):
        p = post("/apply-template", {"messages": msgs, "tools": TOOLS, **KW})["prompt"]
        n = read(p)            # この往復の読み込み
        read(p + call(t))      # モデルが書いた (書いた分は KV に入る)
        out.append(n)
        msgs += [{"role": "assistant", "content": "", "tool_calls": [{"id": "c%d" % t, "type": "function", "function": {"name": "read_file", "arguments": {"path": "/etc/f%d.conf" % t}}}]},
                 {"role": "tool", "tool_call_id": "c%d" % t, "content": result(t)}]
    return out


def append():
    p = post("/apply-template", {"messages": [{"role": "user", "content": "Read /etc/f0.conf ... /etc/f4.conf one at a time."}], "tools": TOOLS, **KW})["prompt"]
    out = []
    for t in range(5):
        out.append(read(p))
        p += call(t)
        read(p)
        p += "<|im_end|>\n<|im_start|>user\n<tool_response>\n" + result(t) + "\n</tool_response><|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
    return out


c = chat()
post("/completion", {"prompt": "x", "n_predict": 0, "cache_prompt": False})  # cache を入れ替える
a = append()
w, r = ntok(call(0)), ntok("<tool_response>\n" + result(0) + "\n</tool_response>")
print("書いた分 %d トークン、結果 %d トークン / 往復" % (w, r))
print("往復      chat  append")
for i, (x, y) in enumerate(zip(c, a)):
    print("%d     %6d  %6d" % (i, x, y))
print("合計(2 往復目以降) chat %d / append %d" % (sum(c[1:]), sum(a[1:])))
