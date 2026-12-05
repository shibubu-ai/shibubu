"""BFCL v3 (Berkeley Function Calling Leaderboard) の非 live の 5 分類。

問題と正解は Hugging Face の gorilla-llm/Berkeley-Function-Calling-Leaderboard から落とす (Apache-2.0)。
判定は BFCL 公式の ast_checker.py の規則を写したもの:
  - 関数名が一致する ('.' と '_' の違いは同じとみなす。FC 形式では '.' が使えないため公式も置き換える)
  - 必須の引数がすべてある。正解にない引数を出さない
  - 値は正解の候補のどれかと一致。文字列は小文字にして空白と , . / - _ * ^ を除いて比べる
  - 型が float の引数に整数を出したものは正解 (公式と同じ)
  - 書いていない任意の引数は、候補に "" があるときだけ正解
  - parallel は呼び出しの数が同じで、順番は問わない
  - irrelevance は、道具を呼ばなければ正解
"""
import itertools, json, os, re, urllib.request

HF = "https://huggingface.co/datasets/gorilla-llm/Berkeley-Function-Calling-Leaderboard/resolve/main/"
SUBSETS = ["simple", "multiple", "parallel", "parallel_multiple", "irrelevance"]
DATA = os.environ.get("BENCH_DATA", os.path.expanduser("~/w/data"))


def _get(rel):
    p = os.path.join(DATA, rel)
    if not os.path.exists(p):
        os.makedirs(os.path.dirname(p), exist_ok=True)
        urllib.request.urlretrieve(HF + rel, p)
    return [json.loads(l) for l in open(p) if l.strip()]


def load(subset, limit=None, stride=True):
    """limit 問を、全体から等間隔に選ぶ (先頭だけだと似た問題に偏るため)。"""
    qs = _get("BFCL_v3_%s.json" % subset)
    ans = {} if subset == "irrelevance" else {a["id"]: a["ground_truth"] for a in _get("possible_answer/BFCL_v3_%s.json" % subset)}
    for q in qs:
        q["subset"] = subset
        q["answer"] = ans.get(q["id"])
    if limit and limit < len(qs):
        step = len(qs) / limit
        qs = [qs[int(i * step)] for i in range(limit)] if stride else qs[:limit]
    return qs


def to_openai_tools(functions):
    """BFCL の関数定義を OpenAI の tools 形式に (type "dict" → "object"、"float" → "number"、"tuple" → "array")。"""
    def fix(s):
        if isinstance(s, dict):
            s = {k: fix(v) for k, v in s.items()}
            t = s.get("type")
            if isinstance(t, str):  # 引数の名前が "type" のときは中身が辞書なので触らない
                s["type"] = {"dict": "object", "float": "number", "tuple": "array", "any": "string"}.get(t, t)
            return s
        if isinstance(s, list):
            return [fix(x) for x in s]
        return s
    return [{"type": "function", "function": {"name": f["name"], "description": f.get("description", ""),
                                              "parameters": fix(f["parameters"])}} for f in functions]


# ------------------------------------------------------------------ 判定

def _norm_str(s):
    return re.sub(r"[ ,./\-_*^]", "", str(s)).lower()


def _same(v, cand, typ):
    if isinstance(cand, str) and isinstance(v, str):
        return _norm_str(v) == _norm_str(cand)
    if typ == "float" and isinstance(v, int) and not isinstance(v, bool):
        v = float(v)
    if isinstance(cand, float) and isinstance(v, int) and not isinstance(v, bool):
        v = float(v)
    if isinstance(cand, (list, tuple)) and isinstance(v, (list, tuple)):
        return len(cand) == len(v) and all(_same(a, b, None) for a, b in zip(v, cand))
    if isinstance(cand, dict) and isinstance(v, dict):
        if set(v) - set(cand):
            return False
        for k, cs in cand.items():
            cs = cs if isinstance(cs, list) else [cs]
            if k not in v:
                if "" not in cs:
                    return False
            elif not any(_same(v[k], c, None) for c in cs):
                return False
        return True
    if type(v) is bool or type(cand) is bool:
        return type(v) is type(cand) and v == cand
    return v == cand


def _norm_name(n):
    return n.replace(".", "_")


def check_call(call, gt, functions):
    """call = {name: {args}}, gt = {name: {param: [候補...]}}"""
    (name, args), = call.items()
    (gname, gargs), = gt.items()
    if _norm_name(name) != _norm_name(gname):
        return False, "wrong function"
    if not isinstance(args, dict):
        return False, "args not object"
    f = next((f for f in functions if _norm_name(f["name"]) == _norm_name(gname)), None)
    props = f["parameters"].get("properties", {}) if f else {}
    req = f["parameters"].get("required", []) if f else []
    for r in req:
        if r not in args:
            return False, "missing required %s" % r
    for k, v in args.items():
        if k not in gargs:
            return False, "unexpected param %s" % k
        typ = props.get(k, {}).get("type")
        if not any(_same(v, c, typ) for c in gargs[k]):
            return False, "bad value %s=%r" % (k, v)
    for k, cs in gargs.items():
        if k not in args and "" not in cs:
            return False, "missing %s" % k
    return True, ""


def score(q, calls):
    """calls: [{name: {args}}, ...] (呼ばなかったら [])。(正解か, 理由) を返す。"""
    if q["subset"] == "irrelevance":
        return (len(calls) == 0, "" if not calls else "called a tool")
    gts = q["answer"]
    if not calls:
        return False, "no call"
    if len(calls) != len(gts):
        return False, "%d calls, expected %d" % (len(calls), len(gts))
    if len(gts) == 1:
        return check_call(calls[0], gts[0], q["function"])
    # parallel: 順不同で 1 対 1 に対応がつくか
    for perm in itertools.permutations(range(len(calls))) if len(calls) <= 6 else [range(len(calls))]:
        if all(check_call(calls[i], gts[j], q["function"])[0] for j, i in enumerate(perm)):
            return True, ""
    return False, "parallel mismatch"
