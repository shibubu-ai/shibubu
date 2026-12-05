"""AppWorld で R1 と R2 を測る (SPEC 12.13)。spec スレッドの experiments/person-yardstick/appworld_run.py をそのまま使い、
モデルへの渡し方 (chat) と指示文だけを差し替える。

  --arm chat     今のやり方。毎往復、会話全体を chat API に渡す (サーバが Jinja の枠で組み直す)。appworld_run.py と同じ
  --arm append   R2: 最初の 1 回だけ枠で組み、その後は「書いた分 + 道具の出力 + 次の assistant の頭」を後ろに足すだけ。
                 /completion に生の文字列を渡す。前の往復を組み直さないので、書いた分を読み直さない (はず)
  --branch       R18: append の上で、API の説明だけを引く往復 (apis.api_docs.* だけを呼ぶコード) を枝として扱う。モデルが
                 説明を引く以外のことを書いた時点で、枝の始まり (説明を引く前の文字列) に戻し、「引いたコード + 説明の要約
                 (名前、引数の名前・型・必須、返り値の形だけ。説明文を落とす)」+ 書いた次の一手、を後ろに足して続ける。
                 混成モデルでは途中を削れないので、戻す先はサーバの保存点 (前置きの使い回し) に任せる。戻した後に読んだ量で見る
  --reorder      R1: 指示文の中の、人ごとに違う所 (名前、メール、電話) を後ろに寄せる。例の中の値は決まった架空の人にする。
                 指示文のほぼ全部が用事をまたいで同じ文字列になり、前の用事の指示文の KV (状態) がそのまま使える

  python3 aw_arms.py --arm append [--reorder] --base-url http://127.0.0.1:8099/v1 --prompt-file .../instructions.txt \
      --split dev --every 3 --limit 6 --experiment NAME --out NAME.jsonl --steps-out NAME.steps.jsonl --resume
appworld_run.py と同じ場所 (./data のある場所) で動かす。appworld_run.py を同じフォルダか PYTHONPATH に置く。"""
import json, os, re, sys, urllib.request

ARM = "chat"
if "--arm" in sys.argv:
    i = sys.argv.index("--arm"); ARM = sys.argv[i + 1]; del sys.argv[i:i + 2]
REORDER = "--reorder" in sys.argv
if REORDER:
    sys.argv.remove("--reorder")
BRANCH = "--branch" in sys.argv  # R18: API の説明を引く往復を枝にして、抜けたら枝の始まりに戻して要約だけ足す (append の腕の上で)
if BRANCH:
    sys.argv.remove("--branch")

import appworld_run as ar  # noqa: E402

EXAMPLE = {"main_user.first_name": "Alex", "main_user.last_name": "Example", "main_user.email": "alex.example@gmail.com",
           "main_user.phone_number": "5550100000"}

if REORDER:
    _render = ar.render

    def render(template, task):
        # 最後の「My name is ... Task:」より前にある人の値は、決まった架空の人にする (例の会話の中だけ)
        k = template.rfind("My name is:")
        head = re.sub(r"\{\{\s*(main_user\.[\w]+)\s*\}\}", lambda m: EXAMPLE[m.group(1)], template[:k])
        return _render(head + template[k:], task)
    ar.render = render


def _post(base, path, body):
    req = urllib.request.Request(base + path, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=3600) as r:
        return json.loads(r.read())


import ast  # noqa: E402

_state = {}
R18_LOG = os.environ.get("R18_LOG")


def is_lookup(code):
    calls = re.findall(r"apis\.(\w+)\.", code)
    return bool(calls) and all(c == "api_docs" for c in calls)


def _short(v):
    if isinstance(v, dict):
        return {k: _short(x) for k, x in v.items() if k not in ("description", "constraints")}
    if isinstance(v, list):
        return [_short(x) for x in v]
    return v


def compact(output):
    """説明の要約。読めない形 (print が複数など) はそのまま返す"""
    txt = output.strip()
    for parse in (json.loads, ast.literal_eval):
        try:
            v = parse(txt)
            break
        except Exception:
            v = None
    if v is None:
        return output, False
    if isinstance(v, dict) and "parameters" in v:
        p = ", ".join("%s: %s%s" % (x.get("name"), x.get("type"), "" if x.get("required") else " = %r" % (x.get("default"),))
                      for x in v.get("parameters", []))
        rs = (v.get("response_schemas") or {}).get("success")
        return "%s.%s(%s) -> %s\n" % (v.get("app_name"), v.get("api_name"), p, json.dumps(_short(rs))), True
    return json.dumps(_short(v)) + "\n", True
  # 会話ごと (最初の messages の id) の生の文字列と、何通目まで足したか


def chat_append(a, messages):
    base = a.base_url.rstrip("/").rsplit("/v1", 1)[0]
    key = id(messages)
    st = _state.get(key)
    kw = {"chat_template_kwargs": {"enable_thinking": False}}
    if st is None:
        prompt = _post(base, "/apply-template", {"messages": messages, **kw})["prompt"]
        # 枠の文字列を、決まった印で 1 回だけ調べる: assistant の発言の後ろ → 次の user → 次の assistant の頭
        probe = _post(base, "/apply-template", {"messages": [{"role": "user", "content": "QQQ1"}, {"role": "assistant", "content": "AAA1"},
                                                            {"role": "user", "content": "QQQ2"}], **kw})["prompt"]
        after_a = probe[probe.index("AAA1") + 4: probe.index("QQQ2")]
        after_u = probe[probe.index("QQQ2") + 4:]
        st = _state[key] = {"prompt": prompt, "n": len(messages), "after_a": after_a, "after_u": after_u}
    else:
        new = messages[st["n"]:]
        for m in new:
            if BRANCH and m["role"] == "assistant":
                code = m["content"]
                if is_lookup(code):
                    if st.get("b0") is None:  # 枝の始まり: この一手を書かせた時の文字列
                        st["b0"], st["bcode"], st["bout"], st["bfull"] = st["prompt"], [], [], 0
                    st["bcode"].append(code.strip())
                    st["pending"] = True
                elif st.get("b0") is not None:  # 枝を抜けた: 戻して要約だけ足し、次の一手を続ける
                    full = len(st["prompt"]) - len(st["b0"])
                    outs = [compact(o) for o in st["bout"]]
                    folded = ("\n".join(st["bcode"]) + "\n\n" + st["after_a"] + "Output:\n```\n" + "".join(o for o, _ in outs) + "```\n\n"
                              + st["after_u"])
                    st["prompt"] = st["b0"] + folded
                    st.setdefault("folds", []).append(dict(steps=len(st["bcode"]), chars_before=full, chars_after=len(folded),
                                                           parsed=sum(ok for _, ok in outs), outs=len(outs)))
                    if R18_LOG:
                        with open(R18_LOG, "a") as f:
                            f.write(json.dumps(dict(conv=key, **st["folds"][-1])) + "\n")
                    st["b0"] = None
            if m["role"] == "assistant":
                st["prompt"] += m["content"] + st["after_a"]
            else:
                if BRANCH and st.get("pending"):
                    o = m["content"]
                    o = o[len("Output:\n```\n"):] if o.startswith("Output:\n```\n") else o
                    st["bout"].append(o.rsplit("```", 1)[0])
                    st["pending"] = False
                st["prompt"] += m["content"] + st["after_u"]
        st["n"] = len(messages)
    r = _post(base, "/completion", {"prompt": st["prompt"], "n_predict": a.max_tokens, "temperature": 0, "seed": 100,
                                     "cache_prompt": True, "stop": ["<|im_end|>"]})
    tm = r.get("timings", {})
    cached = tm.get("cache_n", 0) or 0
    return {"choices": [{"message": {"content": r.get("content", "")}}],
            "usage": {"prompt_tokens": cached + tm.get("prompt_n", 0), "completion_tokens": tm.get("predicted_n", 0),
                      "prompt_tokens_details": {"cached_tokens": cached}},
            "timings": tm}


if ARM == "append":
    ar.chat = chat_append
elif ARM != "chat":
    raise SystemExit("unknown arm")

if __name__ == "__main__":
    ar.main()
