"""spec 2 の頼み（2026-12-01 06:17Z）: 誤りの後始末の往復（4B の易しい組で往復の 16.7%）は、何の誤りか。モデルなし。

  cd <AppWorld の data のある場所> && python <repo>/experiments/approach/error_types.py --exps q35_4b_react_easy12[,...] --out err.json

experiments/outputs/<exp>/tasks/<id>/logs/environment_io.md の「Execution failed」を 1 つずつ型に分ける。
数だけを出す（誤りの文や用事の中身は出さない）。型の決まり（上から順に最初に当たったもの）:
  args_shape     引数の形: 422 で欄が足りない・型が違う、余計な引数、予期しない引数
  auth           認証: 401、access token の誤り
  unknown_api    無い API や無い属性を呼んだ（apis.x.y が無い）
  value_semantic 値の誤り: 422 や 404 などで、形は合っているが中身が無い・合わない
  response_shape 返事の形の取り違え: KeyError、TypeError、IndexError、AttributeError（API 以外）
  loop_limit     呼び出しの上限（1,000 回）や時間切れ（めくりの終わり忘れなど）
  （response_shape には、一覧から探して見つからなかった StopIteration と ValueError も入れる）
  code           コードの誤り: SyntaxError、IndentationError、NameError
  other          そのほか
"""
import argparse
import glob
import json
import os
import re
from collections import Counter

RULES = [
    ("args_shape", r"status code is 422:\s*\{[^}]*(Validation error|field required)|status code is 422:.*(field required|missing|not a valid|Input should be|type_error|value_error)|"
                   r"[Uu]nexpected (keyword|parameter)|[Ee]xtra parameter|got an unexpected|required positional|Validation error"),
    ("auth", r"status code is 401|[Aa]ccess token|Unauthorized|not authorized"),
    ("unknown_api", r"No API named|has no attribute '[a-z_]+'.*\n?.*apis\.|ApiCollection|is not a valid API"),
    ("value_semantic", r"status code is (4\d\d)"),
    ("loop_limit", r"Number of requests exceeded|maximum recursion|Timeout|timed out"),
    ("response_shape", r"\b(KeyError|TypeError|IndexError|AttributeError|StopIteration|ValueError)\b"),
    ("code", r"\b(SyntaxError|IndentationError|NameError)\b"),
]


def kind(block):
    for name, pat in RULES:
        if re.search(pat, block, re.S):
            return name
    return "other"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--exps", required=True)
    ap.add_argument("--out", default="err.json")
    a = ap.parse_args()
    res = {}
    for e in a.exps.split(","):
        c, n_inter, per_task = Counter(), 0, {}
        for f in sorted(glob.glob(os.path.join("experiments", "outputs", e, "tasks", "*", "logs", "environment_io.md"))):
            txt = open(f, errors="replace").read()
            inter = re.split(r"\n### Environment Interaction \d+", txt)
            n_inter += max(len(inter) - 1, 0)
            k = Counter()
            for b in inter:
                if "Execution failed" in b:
                    k[kind(b[b.index("Execution failed"):][:3000])] += 1
            c.update(k)
            per_task[f.split(os.sep)[-3]] = sum(k.values())
        tot = sum(c.values())
        res[e] = dict(interactions=n_inter, failed=tot, failed_share=round(tot / max(n_inter, 1), 4),
                      types={k: v for k, v in c.most_common()},
                      types_share={k: round(v / max(tot, 1), 3) for k, v in c.most_common()},
                      tasks_with_failure=sum(1 for v in per_task.values() if v))
        print(e, json.dumps(res[e]), flush=True)
    json.dump(res, open(a.out, "w"), indent=1)


if __name__ == "__main__":
    main()
