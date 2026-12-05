"""E15x 段 2: 別の型の課題の解答から作った「部品」のライブラリを、課題文の直後に足す (AppWorld、dev のみの参考値)。
ライブラリの単位は解答の最上位の文 (4 行以内。3 行まとまりの代わりに、文を途中で切らない単位にした) (login、ページ送り、同じアプリの API の並び)。文字列の値は "..." に伏せる。
自分の型の解答は必ず除く。腕は環境変数 E15_ARM: all (全型から) / same (課題文に出るアプリを使う型だけから)。
どちらも同じ数 (E15_CHUNKS、既定 12 まとまり) を、型をまたいで多く出る順に選ぶ。課題文・解答の中身は記録に残さない。
ライブラリは dev の金の解答から作るので、test に使うときは train 由来に作り直す (bench/datagen の leak.Gate を通す)。"""
import os, re, sys
from collections import defaultdict
sys.path.insert(0, os.path.dirname(__file__))
from plain import Variant as Plain
from shape import Variant as Shape

STR = re.compile(r"""("(?:\\.|[^"\\])*"|'(?:\\.|[^'\\])*')""")
APPS = {"spotify": "spotify", "venmo": "venmo", "phone": "phone", "file system": "file_system", "file_system": "file_system", "simple note": "simple_note",
        "simplenote": "simple_note", "splitwise": "splitwise", "todoist": "todoist", "amazon": "amazon", "gmail": "gmail"}
UNIV = int(os.environ.get("E15_UNIV", "10"))  # 出る型がこれ以上の文は定型として除く (全 19 型の約半分)
CAP = int(os.environ.get("E15_CHUNKS", "12"))


def _code_lines(code):
    """解答の最上位の文を 1 つずつ (4 行以内のものだけ) まとまりにする。文字列の値は伏せる。途中で切れた文は作らない。"""
    import ast
    out = []
    try:
        tree = ast.parse(code)
    except SyntaxError:
        return out
    for n in tree.body:
        seg = ast.get_source_segment(code, n) or ""
        seg = "\n".join(l for l in seg.splitlines() if l.strip() and not l.strip().startswith("#"))
        if 0 < seg.count("\n") + 1 <= 4:
            out.append(STR.sub('"..."', seg))
    return out


def _apps_of(text):
    t = text.lower()
    return {v for k, v in APPS.items() if k in t}


def build_all(split="dev"):
    from appworld import load_task_ids
    from appworld.task import Task
    tasks = {}
    for tid in load_task_ids(split):
        t = Task.load(task_id=tid, ground_truth_mode="full")
        code = t.ground_truth.compiled_solution_code_body
        used = set(re.findall(r"apis\.(\w+)\.", code)) - {"supervisor", "api_docs"}
        tasks[tid] = dict(g=tid.rsplit("_", 1)[0], instr=t.instruction, lines=_code_lines(code), apps=used)
    return tasks


def inject(tasks, tid):
    """E15x 差し込み腕: 課題文からアプリが決まったら、そのアプリの API を使う他の型の部品を、アプリごとに 1〜2 個だけ (全体で 2 個以内) 足す。
    自分の型・定型は除く。課題文と解答の中身は共有しない (文字列の値は伏せる)。"""
    me = tasks[tid]
    want = sorted(_apps_of(me["instr"]) - {"gmail"} or _apps_of(me["instr"]))
    chunks = defaultdict(set)
    order = []
    for o, v in tasks.items():
        if v["g"] == me["g"]:
            continue
        for c in v["lines"]:
            if c not in chunks:
                order.append(c)
            chunks[c].add(v["g"])
    order = [c for c in order if len(chunks[c]) < UNIV]
    per = 1 if len(want) >= 2 else 2
    picked = []
    for app in want:
        cand = sorted([c for c in order if f"apis.{app}." in c and c not in picked], key=lambda c: (-len(chunks[c]), order.index(c)))
        picked += cand[:per]
    picked = picked[:2]
    if not picked:
        return ""
    return "\n\nSnippet(s) from solved tasks of other kinds that use the same app (adapt the values to your task):\n" + \
        "\n".join("```python\n" + c + "\n```" for c in picked) + "\n"


def library(tasks, tid, arm, cap=CAP):
    me = tasks[tid]
    if arm == "inject":
        return inject(tasks, tid)
    want = _apps_of(me["instr"])
    chunks = defaultdict(set)  # まとまり -> 出る型
    order = []
    for o, v in tasks.items():
        if v["g"] == me["g"]:
            continue
        if arm == "same" and not (want & v["apps"]):
            continue
        for c in v["lines"]:
            if c not in chunks:
                order.append(c)
            chunks[c].add(v["g"])
    order = [c for c in order if len(chunks[c]) < UNIV]  # 大半の型に出る定型 (supervisor の呼び出しなど。公式の指示文の例にもある) は除く
    ranked = sorted(order, key=lambda c: (-len(chunks[c]), order.index(c)))
    picked = ranked[:cap]
    return "\n\nSnippets from solved tasks of other kinds (parts that may be reusable here; adapt the values to your task):\n" + \
        "\n".join("```python\n" + c + "\n```" for c in picked) + "\n"


class Variant(Shape):
    name = "e15lib"
    layer = "OS (他の型の解答の部品を課題文の直後に足す)"
    about = "E15x: 他の型の金の解答から作った 3 行まとまりのライブラリを課題文の直後に足す (腕は E15_ARM=all|same、none は何も足さない)"

    def __init__(self, engine):
        super().__init__(engine)
        self.arm = os.environ.get("E15_ARM", "same")
        self.tasks = build_all(os.environ.get("E15_SPLIT", "dev"))
        self.libs = {t: library(self.tasks, t, self.arm) for t in self.tasks} if self.arm != "none" else {}
        self.by_instr = {v["instr"]: t for t, v in self.tasks.items()}

    def rewrite_code(self, code):
        return code

    def rewrite_messages(self, messages):
        if self.arm == "none":
            return messages
        for m in messages:
            c = m.get("content")
            if not isinstance(c, str) or "solved tasks" in c:
                continue
            for ins, tid in self.by_instr.items():
                if ins in c:
                    m["content"] = c.rstrip("\n") + self.libs[tid]
                    return messages
        return messages
