"""生の記録 → SFT 用の JSONL。形式は差し替え可 (FORMATS に関数を足すだけ)。

書き出しの流れ (export): 生の記録を全部読む → 混入検査 (Gate) → 残す条件 (solve.accepted) → 形式へ変換 → 書き出し →
書き出したファイルをもう一度 Gate に通す (迂回の検出)。落とした件は理由つきで manifest に残す。生の記録は消さない。
形式 (関数 rec -> 例のリスト) の約束: 各例の meta に task_id と split を入れる (再検査がそれを読む)。
"""
import collections, json, os

from . import solve
from .leak import Gate, LeakError, gate_file

FORMATS = {}


def fmt(name):
    def deco(f):
        FORMATS[name] = f
        return f
    return deco


def _meta(rec, reward=1.0):
    return {"task_id": rec["task_id"], "scenario": rec["scenario"], "split": rec["split"], "source": rec.get("source", {}),
            "commit": rec.get("commit"), "commit_dirty": rec.get("commit_dirty"), "prompt_sha": rec.get("prompt_sha"),
            "reward": reward, "attempt": rec.get("attempt"), "steps": len(rec["steps"])}


def _err_steps(rec):
    """実行が例外になった歩の assistant 発話の位置 (messages の中の番号)。先頭は prompt (user)、以後 assistant, user の交互。"""
    return {2 * (s["n"] - 1) + 1 for s in rec["steps"] if "exec_error" in s["marks"] or "no_code" in s["marks"]}


@fmt("messages")
def to_messages(rec, mask_error_steps=True, **_):
    """1 軌跡 = 1 例。loss_mask は messages と同じ長さ。assistant の発話だけ 1。mask_error_steps なら、実行が例外になった発話は 0 (文脈には残す=直しの手本)。"""
    bad = _err_steps(rec) if mask_error_steps else set()
    mask = [1 if m["role"] == "assistant" and i not in bad else 0 for i, m in enumerate(rec["messages"])]
    return [{"messages": rec["messages"], "loss_mask": mask, "meta": _meta(rec)}]


@fmt("steps")
def to_steps(rec, mask_error_steps=True, **_):
    """1 歩 = 1 例 (prompt = それまでの会話、completion = その歩の assistant 発話)。誤りの歩は mask_error_steps なら出さない。"""
    bad = _err_steps(rec) if mask_error_steps else set()
    return [{"prompt": rec["messages"][:i], "completion": m, "meta": {**_meta(rec), "step": (i + 1) // 2}}
            for i, m in enumerate(rec["messages"]) if m["role"] == "assistant" and i not in bad]


def roundtrip(example, rec):
    """往復検査: 書き出した例から会話を組み直すと、生の記録の会話と一字一句同じか。違えば説明の文字列、同じなら None。"""
    if "messages" in example:
        got = example["messages"]
    else:
        got = example["prompt"] + [example["completion"]]
        return None if got == rec["messages"][:len(got)] else "steps の prompt+completion が生の会話の先頭と違う"
    return None if got == rec["messages"] else "messages が生の会話と違う"


def read_raw(paths):
    for p in paths:
        for l in open(p, encoding="utf-8"):
            if l.strip():
                yield json.loads(l)


def export(raw_paths, out_path, gate, fmt_name="messages", current_prompt_sha=None, **opts):
    """戻り値は manifest (dict)。out_path に JSONL、out_path + ".manifest.json" に件数と落とした理由。"""
    f = FORMATS[fmt_name]
    dropped = collections.Counter()
    detail, n_rec, n_ex, shas = [], 0, 0, collections.Counter()
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as out:
        for rec in read_raw(raw_paths):
            n_rec += 1
            why = gate.reasons(rec["task_id"], rec["split"])
            if why:
                dropped["混入検査"] += 1; detail.append({"task_id": rec["task_id"], "attempt": rec.get("attempt"), "drop": "混入検査: " + "; ".join(why)}); continue
            if rec.get("source", {}).get("test_only") and not opts.get("allow_test_only"):
                dropped["検査用の軌跡"] += 1; detail.append({"task_id": rec["task_id"], "attempt": rec.get("attempt"), "drop": "検査用の軌跡 (test_only)"}); continue
            if not solve.accepted(rec):
                o = rec["official"]["success"]; h = rec["hole"]["ok"]
                k = "公式が通さない" if not o else ("穴の検査" if not h else "完了を宣言していない")
                dropped[k] += 1; detail.append({"task_id": rec["task_id"], "attempt": rec.get("attempt"), "drop": k}); continue
            for ex in f(rec, **{k: v for k, v in opts.items() if k != "allow_test_only"}):
                bad = roundtrip(ex, rec)
                if bad:
                    raise LeakError("往復検査に失敗 %s: %s" % (rec["task_id"], bad))
                out.write(json.dumps(ex, ensure_ascii=False) + "\n"); n_ex += 1
            shas[rec.get("prompt_sha")] += 1
    gate_file(out_path, gate)  # 書き出しの再検査 (形式の関数が meta を落とすなどの迂回を見つける)
    man = {"format": fmt_name, "options": opts, "raw_records": n_rec, "examples": n_ex, "dropped": dict(dropped), "dropped_detail": detail,
           "prompt_sha": dict(shas)}
    if current_prompt_sha and set(shas) - {current_prompt_sha}:
        man["warning"] = "書き出した軌跡の指示文 (prompt_sha) が今の指示文 %s と違う: %s。学習と本番で文字が同じでない" % (current_prompt_sha, dict(shas))
    json.dump(man, open(out_path + ".manifest.json", "w", encoding="utf-8"), ensure_ascii=False, indent=1)
    return man
