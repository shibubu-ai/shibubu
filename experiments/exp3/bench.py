"""計測 3: 道具呼び出しの出力形式を比べる。
  B  : Qwen 標準の <tool_call> JSON を自由に生成
  B2 : 同じ JSON を文法 (GBNF) で強制
  C  : 「番号 引数...」の短い命令を文法で強制
  C2 : 「道具名 引数...」の短い命令を文法で強制
llama-server を --port 8099 で起動してから実行する。"""
import json, os, re, sys, urllib.request
U = "http://127.0.0.1:8099"
HERE = os.path.dirname(os.path.abspath(__file__))
tools = [json.loads(l) for l in open(os.path.join(HERE, "..", "exp1", "tools.json")) if l.strip()]
names = [t["name"] for t in tools]
req = {t["name"]: t["inputSchema"]["required"] for t in tools}
typ = {t["name"]: {k: v.get("type") for k, v in t["inputSchema"]["properties"].items()} for t in tools}
cases = [json.loads(l) for l in open(os.path.join(HERE, "cases.jsonl")) if l.strip()]

def post(body):
    r = urllib.request.Request(U + "/completion", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    return json.loads(urllib.request.urlopen(r, timeout=600).read())

tool_block = "\n".join(json.dumps({"type": "function", "function": {"name": t["name"], "description": t["description"], "parameters": t["inputSchema"]}}) for t in tools)
SYS_JSON = ("You are a helpful assistant.\n\n# Tools\n\nYou may call one or more functions to assist with the user query.\n\n"
            "You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + tool_block + "\n</tools>\n\n"
            "For each function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:\n"
            "<tool_call>\n{\"name\": <function-name>, \"arguments\": <args-json-object>}\n</tool_call>")
sig = "\n".join("%d = %s(%s)" % (i, n, ", ".join(req[n])) for i, n in enumerate(names))
SYS_C = ("You are a helpful assistant.\n\n# Tools\n\n<tools>\n" + tool_block + "\n</tools>\n\n"
         "Call exactly one tool by writing its number, then its required arguments in order, separated by spaces. "
         "Strings are in double quotes.\n" + sig + "\nExample: 3 \"/tmp\" \"*.txt\"")

def prompt(system, user):
    return "<|im_start|>system\n%s<|im_end|>\n<|im_start|>user\n%s<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % (system, user)

STR = r'str ::= "\"" [^"\n]* "\""' + "\n" + 'int ::= [0-9]+\n' + r'arr ::= "[" str ("," " "? str)* "]"' + "\n"
def gtype(n, k): return {"string": "str", "integer": "int", "array": "arr"}[typ[n][k]]
def gram_json():
    alts = []
    for n in names:
        args = ' ", " '.join('"\\"%s\\": " %s' % (k, gtype(n, k)) for k in req[n])
        alts.append('"<tool_call>\\n{\\"name\\": \\"%s\\", \\"arguments\\": {" %s "}}\\n</tool_call>"' % (n, args))
    return "root ::= " + " | ".join("(" + a + ")" for a in alts) + "\n" + STR
def gram_c():
    alts = []
    for i, n in enumerate(names):
        alts.append('"%d" ' % i + " ".join('" " ' + gtype(n, k) for k in req[n]))
    return "root ::= " + " | ".join("(" + a + ")" for a in alts) + "\n" + STR

SYS_C2 = ("You are a helpful assistant.\n\n# Tools\n\n<tools>\n" + tool_block + "\n</tools>\n\n"
          "Call exactly one tool by writing its name, then its required arguments in order, separated by spaces. "
          "Strings are in double quotes.\n" + "\n".join("%s(%s)" % (n, ", ".join(req[n])) for n in names) +
          "\nExample: search_files \"/tmp\" \"*.txt\"")
def gram_c2():
    alts = ['"%s" ' % n + " ".join('" " ' + gtype(n, k) for k in req[n]) for n in names]
    return "root ::= " + " | ".join("(" + a + ")" for a in alts) + "\n" + STR
def parse_c2(text):
    m = re.match(r"\s*(\w+)(.*)", text, re.S)
    if not m or m.group(1) not in names: return None, ""
    return m.group(1), m.group(2)

def parse_json(text):
    m = re.search(r"<tool_call>\s*(\{.*\})\s*</tool_call>", text, re.S)
    if not m: return None, ""
    try: o = json.loads(m.group(1))
    except Exception: return None, ""
    return o.get("name"), json.dumps(o.get("arguments", {}), ensure_ascii=False)
def parse_c(text):
    m = re.match(r"\s*(\d+)(.*)", text, re.S)
    if not m or int(m.group(1)) >= len(names): return None, ""
    return names[int(m.group(1))], m.group(2)

def run(label, system, grammar, parse):
    post({"prompt": prompt(system, "hi"), "n_predict": 1, "cache_prompt": True, "id_slot": 0})  # システム部分を KV に載せる
    ok_tool = ok_all = 0; toks = 0; ms = 0.0; fails = []
    for c in cases:
        body = {"prompt": prompt(system, c["q"]), "n_predict": 96, "cache_prompt": True, "id_slot": 0, "temperature": 0, "stop": ["<|im_end|>"]}
        if grammar: body["grammar"] = grammar
        r = post(body); t = r["timings"]
        toks += t["predicted_n"]; ms += t["predicted_ms"]
        name, args = parse(r["content"])
        a = name == c["tool"]
        b = a and all(s.lower() in args.lower() for s in c["args"])
        ok_tool += a; ok_all += b
        if not b: fails.append((c["q"][:40], r["content"][:70].replace("\n", " ")))
    n = len(cases)
    print("%-3s tool %2d/%d  tool+args %2d/%d  tokens/call %5.1f  ms/call %6.0f" % (label, ok_tool, n, ok_all, n, toks / n, ms / n))
    if "-v" in sys.argv:
        for f in fails: print("     x", f)
    return dict(label=label, tool=ok_tool, both=ok_all, n=n, tok=toks / n, ms=ms / n)

if __name__ == "__main__":
    res = [run("B", SYS_JSON, None, parse_json), run("B2", SYS_JSON, gram_json(), parse_json), run("C", SYS_C, gram_c(), parse_c), run("C2", SYS_C2, gram_c2(), parse_c2)]
    json.dump(res, open(os.path.join(HERE, "last_run.json"), "w"), indent=1)
