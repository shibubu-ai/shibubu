"""murasaki の呼び出しの層 (runtime v0 と同じ考え方) を BFCL に合わせたもの。
  - 道具の説明は基準と同じ JSON を system に置く
  - 呼び出しは 1 行に「道具名 必須の引数... 任意の引数=値...」。値は JSON の書き方
  - 文法 (GBNF) で、ある道具・ある引数・型・enum の候補しか書けないようにする
  - 道具が合わないときは none と書ける (BFCL の irrelevance のため)
  - 同じ呼び出しが続いたら 1 つにまとめる (runtime v0 の繰り返し止め)
"""
import json, re, sys, os, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import bfcl

G_BASE = r'''
ws ::= " "?
jstr ::= "\"" ( [^"\\\n] | "\\" ["\\/bfnrtu] )* "\""
int ::= "-"? [0-9]+
num ::= "-"? [0-9]+ ( "." [0-9]+ )? ( [eE] [-+]? [0-9]+ )?
bool ::= "true" | "false"
val ::= jstr | num | bool | "null" | jarr | jobj
jarr ::= "[" ws ( val ( ws "," ws val )* )? ws "]"
jobj ::= "{" ws ( jstr ws ":" ws val ( ws "," ws jstr ws ":" ws val )* )? ws "}"
none ::= "none"
'''


def _lit(s):
    return '"' + s.replace("\\", "\\\\").replace('"', '\\"') + '"'


def _type_rule(p):
    if "enum" in p and p["enum"]:
        return "(" + " | ".join(_lit(json.dumps(v)) for v in p["enum"]) + ")"
    t = p.get("type", "string")
    return {"string": "jstr", "integer": "int", "number": "num", "float": "num", "boolean": "bool",
            "array": "jarr", "tuple": "jarr", "dict": "jobj", "object": "jobj"}.get(t, "val")


def signature(f):
    props, req = f["parameters"].get("properties", {}), f["parameters"].get("required", [])
    opt = [k for k in props if k not in req]
    return f["name"] + "".join(" " + k for k in req) + "".join(" %s=..." % k for k in opt)


def grammar(functions):
    calls = []
    for f in functions:
        props, req = f["parameters"].get("properties", {}), f["parameters"].get("required", [])
        s = _lit(f["name"]) + "".join(' " " ' + _type_rule(props.get(k, {})) for k in req if k in props)
        s += "".join(' ( " " %s %s )?' % (_lit(k + "="), _type_rule(props[k])) for k in props if k not in req)
        calls.append("(" + s + ")")
    return ("root ::= none | call ( \"\\n\" call )*\ncall ::= " + " | ".join(calls) + "\n" + G_BASE)


def system(functions, base_system=""):
    block = "\n".join(json.dumps(t, ensure_ascii=False) for t in bfcl.to_openai_tools(functions))
    sigs = "\n".join(signature(f) for f in functions)
    return ((base_system + "\n\n" if base_system else "") + "You are a helpful assistant.\n\n# Tools\n\n<tools>\n" + block +
            "\n</tools>\n\nTo call a tool, write its name, then its required arguments in order, then any optional "
            "arguments as name=value, separated by spaces. Values are written as JSON (strings in double quotes).\n" + sigs +
            "\nIf the request needs several calls, write one call per line. "
            "If none of the tools can do what the user asks, write only: none")


_dec = json.JSONDecoder()


def parse_line(line, functions):
    m = re.match(r"\s*([\w.\-]+)", line)
    if not m:
        return None
    name = m.group(1)
    f = next((f for f in functions if f["name"] == name), None)
    if not f:
        return None
    req = f["parameters"].get("required", [])
    i, args, pos = m.end(), {}, 0
    while i < len(line):
        while i < len(line) and line[i] == " ":
            i += 1
        if i >= len(line):
            break
        km = re.match(r"([\w.\-]+)=", line[i:])
        key = None
        if km:
            key, i = km.group(1), i + km.end()
        try:
            v, j = _dec.raw_decode(line, i)
        except ValueError:
            return {name: args}
        if key is None:
            if pos >= len(req):
                break
            key = req[pos]; pos += 1
        args[key] = v
        i = j
    return {name: args}


class Variant:
    name = "short"
    layer = "言語 (呼び出しの形式と文法)"
    stage = "W1 (形を替える版)"
    about = "murasaki の短い呼び出し形式 + 文法 (道具・引数・型・enum を強制) + 繰り返し止め"

    def __init__(self, engine):
        self.e = engine

    def prompt(self, q):
        msgs = q["question"][0]
        sys_extra = "\n".join(m["content"] for m in msgs if m["role"] == "system")
        p = "<|im_start|>system\n" + system(q["function"], sys_extra) + "<|im_end|>\n"
        for m in msgs:
            if m["role"] != "system":
                p += "<|im_start|>%s\n%s<|im_end|>\n" % (m["role"], m["content"])
        return p + "<|im_start|>assistant\n<think>\n\n</think>\n\n"

    def bfcl(self, q):
        t = time.time()
        r = self.e.complete(self.prompt(q), n_predict=400, grammar=grammar(q["function"]), stop=["<|im_end|>"])
        ms = (time.time() - t) * 1000
        text = r["content"].strip()
        calls = []
        if text != "none":
            for line in text.split("\n"):
                c = parse_line(line, q["function"])
                if c and (not calls or c != calls[-1]):
                    calls.append(c)
        tm = r["timings"]
        return {"calls": calls, "prompt_tok": tm["prompt_n"], "gen_tok": tm["predicted_n"], "prompt_ms": tm["prompt_ms"], "gen_ms": tm["predicted_ms"], "ms": ms, "raw": text[:600]}
