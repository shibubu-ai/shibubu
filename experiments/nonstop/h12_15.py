"""SPEC 12.15 の段 0 (モデルなし): 違っていた申告とお手本の解の呼び出しの記録に、H17、H18、H19 を当てる。

H17 値に「全部か、一部か」の印: 満杯のまま止めた一覧や失敗した呼び出しの戻り値の中の値が、
    後の状態を変える呼び出しの引数か最後の答えに使われていたら引っかける (使われていなければ通す)。
H18 依頼文の覆い: 依頼文に出る名前 (大文字で始まる語の並び)、数、日付のうち、状態を変える呼び出しの引数にも答えにも、
    途中の読み出しの引数にも出てこない物があれば引っかける。
H19 実在しない値: 状態を変える呼び出しの引数の値のうち、前の読み出しの戻り値にも依頼文にも出てこない物の数。
資格の受け渡し (定義の引数に password がある呼び出し) と、終わりの申告は除く。記録には番号と数字だけ書く。

  python3 h12_15.py --claims <outputs/<experiment>/tasks> ... --oracle-ids ... --out h11/h12_15.jsonl
"""
import argparse
import json
import os
import re

import h11_gate as G

G.FULL = True


def atoms(v, out):
    """値の中の原子 (文字列と数) を集める。"""
    if isinstance(v, dict):
        for x in v.values():
            atoms(x, out)
    elif isinstance(v, (list, tuple)):
        for x in v:
            atoms(x, out)
    elif isinstance(v, bool) or v is None:
        pass
    elif isinstance(v, (int, float)):
        out.add(str(v))
    else:
        s = str(v).strip().lower()
        if s:
            out.add(s)
    return out


def task_entities(text):
    names = re.findall(r"\b[A-Z][a-z]+(?:\s+[A-Z][a-z]+)*\b", text)
    stop = {"I", "My", "The", "A", "An", "Please", "What", "How", "Which", "Who", "When", "Give", "Find", "Send", "Add",
            "Mark", "Delete", "Remove", "Update", "Set", "Create", "Move", "Like", "Follow", "Play", "Buy", "Order", "Rate",
            "Reply", "Make", "Get", "Put", "Do", "For", "From", "To", "In", "On", "If", "Also", "Then", "And", "Or", "It"}
    names = [n.lower() for n in names if n.split()[0] not in stop]
    nums = re.findall(r"\b\d+(?:\.\d+)?\b", text)
    return set(names) | set(nums)


def analyze(calls, instruction):
    body = [c for c in calls if c["app"] != "api_docs"]
    claim = body[-1] if body and body[-1]["method"] != "GET" else None
    work = body[:-1] if claim else body
    answer = (claim or {}).get("data", {}).get("answer")
    writes = [c for c in work if c["method"] != "GET" and c["ok"] and not G.credential_call(c)]
    used = set()
    for c in writes:
        atoms(c["data"], used)
    if answer not in (None, ""):
        atoms(answer, used)
    # H17: 一部の値 (満杯のまま止めた一覧の戻り値、失敗した呼び出し) が使われたか
    groups = {}
    for c in work:
        if c.get("paged") and c["ok"]:
            key = (c["app"], c["api"], json.dumps({k: v for k, v in c["data"].items() if k != "page_index"}, sort_keys=True, default=str))
            if key not in groups or c["data"].get("page_index", 0) >= groups[key]["data"].get("page_index", 0):
                groups[key] = c
    partial_vals = set()
    for key, last in groups.items():
        if last.get("n") is not None and last.get("limit") and last["n"] >= last["limit"]:
            for c in work:
                if c.get("paged") and c["ok"] and (c["app"], c["api"]) == key[:2]:
                    atoms(c.get("full"), partial_vals)
    partial_vals -= {s for s in partial_vals if len(s) < 2}
    h17 = bool(partial_vals & used)
    # H18: 依頼文の覆い
    seen_args = set()
    for c in work:
        atoms(c["data"], seen_args)
    ents = task_entities(instruction)
    covered = lambda e: any(e in x for x in used | seen_args)
    missing = [e for e in ents if not covered(e)]
    h18 = bool(missing)
    # H19: 状態を変える呼び出しの引数で、前の読み出しにも依頼文にもない値
    known = set(atoms(instruction.lower().split(), set()))
    h19 = 0
    for c in work:
        if c["method"] == "GET" or not c["ok"] or G.credential_call(c):
            if c["ok"]:
                atoms(c.get("full"), known)
            continue
        vals = atoms(c["data"], set())
        h19 += sum(1 for v in vals if v not in known and not any(v in k for k in known if len(v) > 3))
        atoms(c.get("full"), known)
    h19b, h20, h21 = next_gates(work)
    # H23b (失敗の分けから): 状態を変える用事で、読み出しのどこにも無い答え (「Done」などの文) を申告に付けた
    read_vals = set()
    for c in work:
        if c["ok"]:
            atoms(c.get("full"), read_vals)
    h23b = bool(writes) and answer not in (None, "") and str(answer).strip().lower() not in read_vals
    return dict(h17=h17, h18=h18, n_missing=len(missing), h19=h19, h19b=h19b, h20=h20, h21=h21, h23b=h23b)


def id_vals(c):
    """状態を変える呼び出しの引数のうち、id の型の物 (定義の名前が id / ids で終わる) の値。"""
    out = []
    for k, v in c["data"].items():
        if k == "id" or k.endswith("_id") or k.endswith("_ids"):
            for x in (v if isinstance(v, (list, tuple)) else [v]):
                if x not in (None, ""):
                    out.append(str(x).lower())
    return out


def next_gates(work):
    """SPEC 12.15 の「次の門」(spec 2、PR #248)。
    H19b id の出どころ: id の引数が、前の呼び出しの戻り値に出ていない書き込みがある。
    H20  同じ書き込みの重なり: 同じ道具に同じ引数の状態を変える呼び出しが 2 回以上成功。
    H21  候補が複数あった書き込み: id が 2 件以上を返した読み出しから来て、その後に絞る読み出し (その id を引数に
         した読み出し) も、その一覧の全件への同じ書き込みもない。"""
    h19b = h20 = h21 = 0
    seen_keys = {}
    for i, c in enumerate(work):
        if c["method"] == "GET" or not c["ok"] or G.credential_call(c):
            continue
        key = (c["app"], c["api"], json.dumps(c["data"], sort_keys=True, default=str))
        seen_keys[key] = seen_keys.get(key, 0) + 1
        if seen_keys[key] == 2:
            h20 += 1
        prev = work[:i]
        for v in id_vals(c):
            src = None
            for j in range(len(prev) - 1, -1, -1):
                q = prev[j]
                if q["ok"] and v in atoms(q.get("full"), set()):
                    src = j
                    break
            if src is None:
                h19b += 1
                continue
            full = prev[src].get("full")
            if prev[src]["method"] != "GET" or not isinstance(full, list) or len(full) < 2:
                continue
            narrowed = any(q["method"] == "GET" and v in atoms(q["data"], set()) for q in work[src + 1:i])
            items = [atoms(x, set()) for x in full]
            written = set()
            for q in work:
                if q["method"] != "GET" and q["ok"] and (q["app"], q["api"]) == (c["app"], c["api"]):
                    written |= set(id_vals(q))
            all_written = all(it & written for it in items)
            if not narrowed and not all_written:
                h21 += 1
    return h19b, h20, h21


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--claims", nargs="*", default=[])
    p.add_argument("--oracle-ids", nargs="*", default=[])
    p.add_argument("--out", default="h12_15.jsonl")
    a = p.parse_args()
    items = []
    for d in a.claims:
        for tid in sorted(os.listdir(d)):
            md = os.path.join(d, tid, "logs", "environment_io.md")
            if os.path.exists(md):
                code = G.code_blocks(md)
                if any("complete_task(" in c for c in code):
                    items.append(("agent", tid, code))
    from appworld.task import Task
    for tid in a.oracle_ids:
        t = Task.load(tid, load_ground_truth=True, ground_truth_mode="full")
        items.append(("oracle", tid, [t.ground_truth.compiled_solution_code + "\nsolution(apis, requester)"]))
    rows = []
    for src, tid, code in items:
        calls, completed, success, instruction, apps = G.replay(tid, code, "h12_replay")
        if not completed:
            continue
        r = dict(src=src, id=tid, success=success, **analyze(calls, instruction))
        rows.append(r)
    with open(a.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    wrong = [r for r in rows if not r["success"]]
    right = [r for r in rows if r["success"]]
    print("申告 %d 件 (違っていた %d、正しい %d)" % (len(rows), len(wrong), len(right)))
    for k in ("h17", "h18", "h19b", "h20", "h21", "h23b"):
        print("%s: 当たり %d/%d、空振り %d/%d" % (k.upper(), sum(1 for r in wrong if r[k]), len(wrong), sum(1 for r in right if r[k]), len(right)))
    print("H19: 実在しない値を使った書き込みの値の数 合計 違っていた申告 %d (件 %d)、正しい申告 %d (件 %d)" % (
        sum(r["h19"] for r in wrong), sum(1 for r in wrong if r["h19"]), sum(r["h19"] for r in right), sum(1 for r in right if r["h19"])))


if __name__ == "__main__":
    main()
