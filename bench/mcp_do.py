"""N6 (SPEC 13.15・Issue #639): 1 往復で道具を何回も呼ぶ腕 "plain+n6" の道具 murasaki_do。
  steps を順に実行し、結果をまとめて 1 つで返す。後の段は前の段の結果を名前で参照できる (引数の文字列に $名前 か ${名前})。
  ある段が失敗 (MCP の isError、無ければ "Error" で始まる結果) したら、そこで止め、それまでの結果と失敗を返す。確かめ・切り詰め・more は足さない。
使い方: d = Do(mcp); tools += do_tool(); 呼び出しは d.call(name, args)。ふつうの道具はそのまま素通しする。
"""
import json, re

STEP_CAP = 20000  # 1 段の結果の上限。素の腕の 1 呼び出しの上限 (mcpmark_run.py の res[:20000]) と同じにする
REF = re.compile(r"\$\{(\w+)\}|\$(\w+)")

DO_TOOL = {"type": "function", "function": {
    "name": "murasaki_do",
    "description": ("Run several tool calls in one go, in order, and get all their results back together. "
                    "Prefer this whenever you need 2 or more tool calls whose arguments are already known instead of calling tools one by one. "
                    "steps: a list of {tool, args, name?}. A later step can use an earlier step's result: write $name or ${name} "
                    "inside a string argument and it is replaced by that step's full result text. "
                    "Example: {\"steps\": [{\"tool\": \"list_directory\", \"args\": {\"path\": \".\"}}, {\"tool\": \"read_text_file\", \"args\": {\"path\": \"a.txt\"}}]}. "
                    "If a step fails, the run stops there and returns the results so far plus the error."),
    "parameters": {"type": "object", "properties": {"steps": {"type": "array", "items": {"type": "object", "properties": {
        "tool": {"type": "string"}, "args": {"type": "object"}, "name": {"type": "string"}},
        "required": ["tool", "args"]}}}, "required": ["steps"]}}}


def do_tool():
    return [DO_TOOL]


def _sub(v, env):
    if isinstance(v, str):
        whole = REF.fullmatch(v)
        if whole and (whole.group(1) or whole.group(2)) in env:
            return env[whole.group(1) or whole.group(2)]
        return REF.sub(lambda m: env.get(m.group(1) or m.group(2), m.group(0)), v)
    if isinstance(v, list):
        return [_sub(x, env) for x in v]
    if isinstance(v, dict):
        return {k: _sub(x, env) for k, x in v.items()}
    return v


class Do:
    def __init__(self, mcp):
        self.mcp = mcp
        self.stat = {"do_calls": 0, "do_steps": 0, "do_err_stop": 0}

    def call(self, n, a):
        if n != "murasaki_do":
            return self.mcp.call(n, a)
        steps = a.get("steps")
        if isinstance(steps, str):  # 小さいモデルは配列を文字列で書くことがある
            try:
                steps = json.loads(steps)
            except ValueError:
                steps = None
        if not isinstance(steps, list) or not steps:
            return "Error: murasaki_do needs steps: a non-empty list of {tool, args, name?}"
        self.stat["do_calls"] += 1
        env, out = {}, []
        for i, s in enumerate(steps, 1):
            s = s if isinstance(s, dict) else {}
            tool, args = s.get("tool"), s.get("args") or {}
            label = "[%d%s] %s" % (i, " " + s["name"] if s.get("name") else "", tool)
            if not tool or tool == "murasaki_do":
                res, err = "Error: step %d has no usable tool name" % i, True
            else:
                self.stat["do_steps"] += 1
                res, err = self._call(tool, _sub(args, env))
                res = res[:STEP_CAP]
            out.append("%s:\n%s" % (label, res))
            if err:
                self.stat["do_err_stop"] += 1
                out.append("Stopped at step %d of %d; the steps after it were not run." % (i, len(steps)))
                break
            env[s.get("name") or str(i)] = res
        return "\n\n".join(out)

    def _call(self, n, a):
        f = getattr(self.mcp, "call_checked", None)  # 本物の MCP は isError を返す。無ければ "Error" で始まるかで見る
        if f:
            return f(n, a)
        r = self.mcp.call(n, a)
        return r, r.startswith("Error")

    def close(self):
        self.mcp.close()
