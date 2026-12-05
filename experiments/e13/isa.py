"""E13 段 2: アセンブリ風 (1 行 1 命令) と Python の機械的な行き来。規則は inbox-spec/runner7.md の「E13 段 0 の規則」。
  py_to_isa(code)  -> ISA 風の文字列 (stage0.py の conv と同じ規則。指示文の手本を書き換えるのに使う)
  isa_to_py(text)  -> (python コード, None) か (None, 理由)。理由は行番号と種類だけ (モデルへの修理の依頼文にも使う)
ISA 風の文:
  call X APP.API k=v ...   X = apis.APP.API(k=v, ...)        (X が _ なら戻り値を捨てる。APP.API の前の `apis.` は付いていても読む)
  set X EXPR               X = EXPR
  for V in EXPR / while COND / if COND / elif COND / else   ... end      (入れ子は for/while/if と end の対で表す)
  break / continue / pass  ret EXPR  eval EXPR
インデントは意味を持たない (空白は無視)。空行と # で始まる行は無視する。
"""
import ast, io, re, tokenize


def strip_comments(code):
    toks = [t for t in tokenize.generate_tokens(io.StringIO(code).readline) if t.type != tokenize.COMMENT]
    return "\n".join(l.rstrip() for l in tokenize.untokenize(toks).splitlines() if l.strip())


def _u(n): return ast.unparse(n)


def _apicall(v):
    if isinstance(v, ast.Await): v = v.value
    if isinstance(v, ast.Call) and isinstance(v.func, ast.Attribute) and isinstance(v.func.value, ast.Attribute) \
       and isinstance(v.func.value.value, ast.Name) and v.func.value.value.id == "apis":
        args = [_u(a) for a in v.args] + [(k.arg + "=" if k.arg else "**") + _u(k.value) for k in v.keywords]
        return v.func.value.attr + "." + v.func.attr, args
    return None


def _conv(stmts, out, imports=False):
    for s in stmts:
        if imports and isinstance(s, (ast.Import, ast.ImportFrom)):
            out.append(_u(s))  # 段 3: import の命令 (`import datetime`、`from a import b`) をそのまま 1 行で
        elif isinstance(s, ast.Assign):
            tgt = _u(s.targets[0]) if len(s.targets) == 1 else ",".join(_u(t) for t in s.targets)
            c = _apicall(s.value)
            out.append(("call %s %s %s" % (tgt, c[0], " ".join(c[1]))).rstrip() if c else "set %s %s" % (tgt, _u(s.value)))
        elif isinstance(s, ast.AugAssign):
            out.append("set %s %s" % (_u(s.target), _u(ast.BinOp(s.target, s.op, s.value))))
        elif isinstance(s, ast.Expr):
            c = _apicall(s.value)
            out.append(("call _ %s %s" % (c[0], " ".join(c[1]))).rstrip() if c else "eval %s" % _u(s.value))
        elif isinstance(s, ast.For):
            out.append("for %s in %s" % (_u(s.target), _u(s.iter))); _conv(s.body, out, imports); out.append("end")
        elif isinstance(s, ast.While):
            out.append("while %s" % _u(s.test)); _conv(s.body, out, imports); out.append("end")
        elif isinstance(s, ast.If):
            out.append("if %s" % _u(s.test)); _conv(s.body, out, imports)
            o = s.orelse
            while len(o) == 1 and isinstance(o[0], ast.If):
                out.append("elif %s" % _u(o[0].test)); _conv(o[0].body, out, imports); o = o[0].orelse
            if o: out.append("else"); _conv(o, out, imports)
            out.append("end")
        elif isinstance(s, ast.Return):
            out.append("ret %s" % (_u(s.value) if s.value else ""))
        elif isinstance(s, (ast.Break, ast.Continue, ast.Pass)):
            out.append(type(s).__name__.lower())
        else:
            out.append("eval %s" % _u(s).replace("\n", " "))  # 規則に無い文 (try など) は 1 文のまま


def py_to_isa(code, imports=False):
    out = []
    _conv(ast.parse(strip_comments(code)).body, out, imports)
    return "\n".join(out)


# ---- 逆向き ----
class IsaError(Exception):
    pass


def _split_first(s):
    """最初の空白までの語と残り (括弧・引用符の中の空白では切らない)。"""
    d = 0; q = None
    for i, ch in enumerate(s):
        if q:
            if ch == "\\": continue
            if ch == q: q = None
            continue
        if ch in "'\"": q = ch
        elif ch in "([{": d += 1
        elif ch in ")]}": d -= 1
        elif ch.isspace() and d == 0:
            return s[:i], s[i:].strip()
    return s, ""


def _args(s):
    """`k=v k=v ...` を `k=v, k=v` に。引数の始まりは、深さ 0 の「名前 =」の所。"""
    s = s.strip()
    if not s:
        return ""
    try:
        toks = [t for t in tokenize.generate_tokens(io.StringIO(s).readline)
                if t.type not in (tokenize.NEWLINE, tokenize.NL, tokenize.ENDMARKER, tokenize.INDENT, tokenize.DEDENT)]
    except (tokenize.TokenError, IndentationError, SyntaxError) as e:
        raise IsaError("cannot read the arguments (write every text value in quotes, e.g. password='abc')")
    # 行は 1 行なので、位置は (0, 列)
    starts = []; d = 0
    for i, t in enumerate(toks):
        if t.type == tokenize.OP and t.string in "([{": d += 1
        elif t.type == tokenize.OP and t.string in ")]}": d -= 1
        elif d == 0 and t.type == tokenize.NAME and i + 1 < len(toks) and toks[i + 1].type == tokenize.OP and toks[i + 1].string == "=":
            starts.append(t.start[1])
    if not starts:
        return s  # 位置引数だけ (1 つ) とみなす
    parts = []
    if starts[0] > 0:
        parts.append(s[:starts[0]].strip())
    for a, b in zip(starts, starts[1:] + [len(s)]):
        parts.append(s[a:b].strip())
    return ", ".join(parts)


def isa_to_py(text):
    lines = [l.strip() for l in text.splitlines()]
    out = []; stack = []  # stack: 開いている for/while/if
    for no, raw in enumerate(lines, 1):
        if not raw or raw.startswith("#"):
            continue
        op, rest = _split_first(raw)
        ind = "    " * len(stack)
        try:
            if op == "call":
                var, rest2 = _split_first(rest)
                api, argstr = _split_first(rest2)
                if not var or not api:
                    raise IsaError("call needs: call VAR APP.API key=value ...")
                api = api[5:] if api.startswith("apis.") else api
                if not re.fullmatch(r"\w+\.\w+", api):
                    raise IsaError("the API must look like APP.API")
                expr = "apis.%s(%s)" % (api, _args(argstr))
                out.append(ind + (expr if var == "_" else "%s = %s" % (var, expr)))
            elif op == "set":
                tgt, expr = _split_first(rest)
                if not tgt or not expr:
                    raise IsaError("set needs: set VAR EXPR")
                out.append(ind + "%s = %s" % (tgt, expr))
            elif op == "eval":
                out.append(ind + rest)
            elif op in ("import", "from"):
                out.append(ind + raw)  # 段 3 で足した import の命令 (段 2 では eval import ... だった。eval でも通る)
            elif op == "ret":
                out.append(ind + ("return " + rest).rstrip())
            elif op in ("break", "continue", "pass"):
                out.append(ind + op)
            elif op in ("for", "while", "if"):
                out.append(ind + "%s %s:" % (op, rest)); stack.append(op)
            elif op in ("elif", "else"):
                if not stack or stack[-1] != "if":
                    raise IsaError("%s without a matching if" % op)
                out.append("    " * (len(stack) - 1) + ("%s %s:" % (op, rest) if op == "elif" else "else:"))
            elif op == "end":
                if not stack:
                    raise IsaError("end without a block")
                stack.pop()
                continue
            else:
                raise IsaError("unknown instruction %r" % op[:20])
        except IsaError as e:
            raise IsaError("line %d: %s" % (no, e))
        # 開いたブロックの中が空になる場合 (for ... end の間に何も無い) は pass を入れず、構文エラーにする
    if stack:
        raise IsaError("a block is not closed with end (%d open)" % len(stack))
    code = "\n".join(out)
    try:
        ast.parse(code)
    except SyntaxError as e:
        raise IsaError("not valid after translation: %s (line %s)" % (e.msg, e.lineno))
    return code


def try_isa_to_py(text):
    try:
        return isa_to_py(text), None
    except IsaError as e:
        return None, str(e)
