"""混入検査: 学習に使ってよい課題だけを通す、唯一の関門。

SFT の書き出し (convert.export)、課題選び (pick_tasks)、解かせる前 (solve) の 3 か所が、必ずこの Gate を通る。
通る条件 (全部満たす):
  1. 分割名が allowed_splits (既定 train だけ)
  2. id が train の一覧にある
  3. id が bench/seen.txt や dev・test の一覧にない
  4. **同じシナリオ**が dev・test・seen のどれにもない (AppWorld は 1 シナリオ 3 課題。分割はシナリオ単位で見る)
seen の意味: test の課題で一度でも先生を走らせた id は seen に入れ、学習には使わない (data.md 5 章)。
"""
import json, os

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
SPLITS_JSON = os.path.join(HERE, "appworld_splits.json")  # 課題の id だけ (文面や解は入れない)
SEEN_TXT = os.path.join(BENCH, "seen.txt")


class LeakError(Exception):
    pass


def scenario_of(task_id):
    """AppWorld の id は <シナリオ>_<番号>。シナリオが同じなら同じ話の変形。"""
    return str(task_id).split("_")[0]


def read_seen(path=SEEN_TXT):
    if not os.path.exists(path):
        return set()
    with open(path, encoding="utf-8") as f:
        return {l.split("#")[0].strip() for l in f if l.split("#")[0].strip()}


class Gate:
    def __init__(self, splits, seen=(), allowed_splits=("train",)):
        self.allowed_splits = set(allowed_splits)
        self.train = set(i for s in self.allowed_splits for i in splits.get(s, ()))
        forbidden = {s: set(ids) for s, ids in splits.items() if s not in self.allowed_splits}
        self.forbidden_ids = {i: s for s, ids in forbidden.items() for i in ids}
        self.seen = set(seen)
        self.forbidden_scenarios = {scenario_of(i): s for i, s in self.forbidden_ids.items()}
        for i in self.seen:
            self.forbidden_scenarios.setdefault(scenario_of(i), "seen")

    def reasons(self, task_id, split):
        r = []
        if split not in self.allowed_splits:
            r.append("split=%r は学習に使えない (許可: %s)" % (split, ",".join(sorted(self.allowed_splits))))
        if task_id not in self.train:
            r.append("id が %s の一覧にない" % "/".join(sorted(self.allowed_splits)))
        if task_id in self.seen:
            r.append("seen.txt にある")
        if task_id in self.forbidden_ids:
            r.append("%s の課題" % self.forbidden_ids[task_id])
        sc = self.forbidden_scenarios.get(scenario_of(task_id))
        if sc and task_id not in self.forbidden_ids and task_id not in self.seen:
            r.append("同じシナリオが %s にある" % sc)
        return r

    def check(self, task_id, split="train"):
        r = self.reasons(task_id, split)
        if r:
            raise LeakError("%s: %s" % (task_id, "; ".join(r)))

    def filter(self, ids, split="train"):
        ok, bad = [], {}
        for i in ids:
            r = self.reasons(i, split)
            (bad.__setitem__(i, r) if r else ok.append(i))
        return ok, bad


def load_gate(splits_json=SPLITS_JSON, seen_path=SEEN_TXT, allowed_splits=("train",)):
    if not os.path.exists(splits_json):
        raise SystemExit("分割の一覧が無い (%s)。AppWorld の入った環境で: python3 bench/datagen/cli.py splits" % splits_json)
    with open(splits_json) as f:
        splits = json.load(f)
    return Gate(splits, read_seen(seen_path), allowed_splits)


def pick_tasks(gate, n, start=0, exclude=()):
    """学習用の課題を n 個。シナリオが散るように、各シナリオの先頭の番号から順に取る。train の順は固定。"""
    by = {}
    for i in sorted(gate.train):
        by.setdefault(scenario_of(i), []).append(i)
    order = [ids[k] for k in range(3) for ids in by.values() if k < len(ids)]
    ok, _ = gate.filter([i for i in order if i not in set(exclude)])
    return ok[start:start + n]


def gate_file(path, gate, key_task="task_id", key_split="split"):
    """書き出したあとの再検査 (書き出しの迂回を検出する)。違反の行があれば LeakError。"""
    bad = []
    for n, l in enumerate(open(path, encoding="utf-8"), 1):
        if not l.strip():
            continue
        d = json.loads(l)
        m = d.get("meta", d)
        r = gate.reasons(m[key_task], m.get(key_split, ""))
        if r:
            bad.append("行 %d %s: %s" % (n, m[key_task], "; ".join(r)))
    if bad:
        raise LeakError("書き出しに混入: " + " | ".join(bad[:5]))
    return True
