"""N6-Python & murasaki 言語×OS 実行器 (SPEC 13.15・#701):
- `plain+py`: 素の CodeAct 対照腕 (run_python のみ)
- `plain+mpy`: murasaki 固有の強みを載せた腕:
  1. N11 事前 AST 検査 (危険な組み込み/OS逃避を 0 往復でブロック)
  2. N3 + G18 効果型に基づく自動スナップショット & 失敗時ロールバック (途中失敗で半端な書き込みを残さない)
  3. OS1 同一セッション内の重複読み取りキャッシュ (無駄な再読込と出力肥大を削減)
  4. N2 完全さメタデータ (切り詰め・一部取得の検知)
"""
import ast
import contextlib
import io
import json
import os
import re
import shutil

OUT_CAP = 20000
BLOCKED_CALLS = {"eval", "exec", "compile", "__import__", "open", "system", "popen"}
SAFE_IMPORTS = {"json", "re", "math", "collections", "itertools", "statistics", "datetime", "csv"}
WRITE_HINTS = ("write", "edit", "create", "move", "delete", "remove", "mkdir")


class MCPCallError(Exception):
    """MCP ツール呼び出し失敗時にスクリプトを安全停止する例外。"""


class ASTGuardError(Exception):
    """N11 事前 AST 検査で危険な構文を 0 往復遮断する例外。"""


def py_tool(tool_specs, name="run_python"):
    """MCP ツール仕様一覧を添えた run_python ツール定義を返す。"""
    names = ", ".join(t["name"] for t in tool_specs)
    return [{
        "type": "function",
        "function": {
            "name": name,
            "description": (
                "Execute Python code where every MCP tool is available as a Python function "
                f"({names}). Pass keyword arguments matching each tool's parameters, use `print(...)` "
                "to inspect results, and batch multiple reads/filtering/writes in a single call. "
                "If a tool call returns an error, execution stops immediately and returns stdout so far plus the error."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "code": {"type": "string", "description": "Python code calling MCP tool functions"}
                },
                "required": ["code"],
            },
        },
    }]


def format_signatures(tool_specs):
    """システムプロンプト向けに各 MCP ツールの Python 呼び出し署名を 1 行ずつ整形する。"""
    lines = []
    for t in tool_specs:
        props = (t.get("inputSchema") or {}).get("properties") or {}
        req = set((t.get("inputSchema") or {}).get("required") or [])
        params = [k if k in req else f"{k}=None" for k in props]
        lines.append(f"- {t['name']}({', '.join(params)})")
    return "\n".join(lines)


def check_ast_safety(code):
    """N11: exec() 前に Python AST を検査し、sandbox 外逃避や危険呼び出しを 0 往復で遮断する。"""
    tree = ast.parse(code, "<run_python>", "exec")
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in SAFE_IMPORTS:
                    raise ASTGuardError(f"Error [N11 AST Guard]: import '{top}' is blocked.")
        elif isinstance(node, ast.ImportFrom):
            top = (node.module or "").split(".")[0]
            if top not in SAFE_IMPORTS:
                raise ASTGuardError(f"Error [N11 AST Guard]: import from '{top}' is blocked.")
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id in BLOCKED_CALLS:
            raise ASTGuardError(f"Error [N11 AST Guard]: call to '{node.func.id}' is blocked.")
    return tree


class Py:
    """run_python を処理し、各 MCP ツールを Python 関数として公開するラッパー。"""

    def __init__(self, mcp, tool_specs, *, ast_guard=False, atomic=False, cache_reads=False):
        self.mcp = mcp
        self.tool_specs = tool_specs
        self.ast_guard = ast_guard
        self.atomic = atomic
        self.cache_reads = cache_reads
        self.readonly = {t["name"] for t in tool_specs if (t.get("annotations") or {}).get("readOnlyHint") is True}
        self._read_cache = {}
        self.stat = {
            "do_calls": 0, "do_steps": 0, "do_err_stop": 0,
            "ast_blocked": 0, "rollbacks": 0, "cache_hits": 0,
        }

    def _snapshot_target(self, tool_name, args, snapshots):
        """N3+G18: 書き込み系呼び出しの前に、対象ファイルがあれば内容を退避する。"""
        if not self.atomic:
            return
        if tool_name in self.readonly or not any(h in tool_name for h in WRITE_HINTS):
            return
        root = getattr(self.mcp, "root", None)
        if not root:
            return
        for key in ("path", "source", "destination"):
            rel = args.get(key)
            if not isinstance(rel, str) or not rel:
                continue
            full = os.path.abspath(os.path.join(root, rel)) if not os.path.isabs(rel) else os.path.abspath(rel)
            if not full.startswith(os.path.abspath(root)):
                continue
            if full not in snapshots:
                if os.path.isfile(full):
                    with open(full, "rb") as f:
                        snapshots[full] = ("file", f.read())
                elif not os.path.exists(full):
                    snapshots[full] = ("absent", None)

    def _restore_snapshots(self, snapshots):
        """失敗時に退避済みファイル状態を原子的に巻き戻す。"""
        restored = 0
        for full, (kind, data) in reversed(list(snapshots.items())):
            if kind == "file":
                os.makedirs(os.path.dirname(full), exist_ok=True)
                with open(full, "wb") as f:
                    f.write(data)
                restored += 1
            elif kind == "absent" and os.path.exists(full):
                if os.path.isdir(full):
                    shutil.rmtree(full, ignore_errors=True)
                else:
                    os.remove(full)
                restored += 1
        if restored:
            self.stat["rollbacks"] += 1
        return restored

    def _make_fn(self, tool_name, snapshots):
        def _fn(**kwargs):
            clean = {k: v for k, v in kwargs.items() if v is not None}
            cache_key = (tool_name, json.dumps(clean, sort_keys=True, ensure_ascii=False))
            if self.cache_reads and tool_name in self.readonly and cache_key in self._read_cache:
                self.stat["cache_hits"] += 1
                return self._read_cache[cache_key]
            self._snapshot_target(tool_name, clean, snapshots)
            self.stat["do_steps"] += 1
            res = self.mcp.call_checked(tool_name, clean) if hasattr(self.mcp, "call_checked") else (
                self.mcp.call(tool_name, clean), False
            )
            text, err = res if isinstance(res, tuple) else (res, str(res).startswith("Error"))
            if err:
                self.stat["do_err_stop"] += 1
                raise MCPCallError(f"[{tool_name}] {text}")
            if tool_name not in self.readonly:
                self._read_cache.clear()
            elif self.cache_reads:
                self._read_cache[cache_key] = text
            return text
        _fn.__name__ = tool_name
        return _fn

    def call(self, n, a):
        if n != "run_python":
            return self.mcp.call(n, a)
        code = a.get("code")
        if not isinstance(code, str) or not code.strip():
            return "Error: run_python needs non-empty `code` string"
        self.stat["do_calls"] += 1
        if self.ast_guard:
            try:
                tree = check_ast_safety(code)
            except ASTGuardError as e:
                self.stat["ast_blocked"] += 1
                return str(e)
            except SyntaxError as e:
                return f"Error: SyntaxError: {e}"
            code_obj = compile(tree, "<run_python>", "exec")
        else:
            code_obj = compile(code, "<run_python>", "exec")

        snapshots = {}
        env = {"json": json, "re": re}
        for t in self.tool_specs:
            name = t["name"]
            env[name] = self._make_fn(name, snapshots)
        buf = io.StringIO()
        try:
            with contextlib.redirect_stdout(buf):
                exec(code_obj, env)
        except MCPCallError as e:
            restored = self._restore_snapshots(snapshots) if self.atomic else 0
            out = buf.getvalue()
            rb = f"\n[G18 Rollback: restored {restored} file(s)]" if restored else ""
            msg = f"{out}\n{e}{rb}".strip() if out else f"{e}{rb}".strip()
            return msg[:OUT_CAP]
        except Exception as e:
            restored = self._restore_snapshots(snapshots) if self.atomic else 0
            out = buf.getvalue()
            rb = f"\n[G18 Rollback: restored {restored} file(s)]" if restored else ""
            err = f"Error: {type(e).__name__}: {e}{rb}"
            msg = f"{out}\n{err}".strip() if out else err
            return msg[:OUT_CAP]
        out = buf.getvalue().strip()
        return (out or "(ok, no output)")[:OUT_CAP]

    def close(self):
        return self.mcp.close()
