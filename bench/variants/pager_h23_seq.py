"""I17-A: pager_h23 に「似た用事の道具の並び」を、API の一覧の隣へ足す (AppWorld、spec 2 の指定 2026-12-01)。

モデルが show_api_descriptions(app_name=X) を呼ぶコードを書いたら、その実行の後に、
「別の用事のお手本の解で X のどの API が使われたか」を、使った場面の数の多い順に最大 13 個、名前だけ出力に足す。選ぶのはモデル。
並びの元は train の場面のお手本だけ (bench/variants/seq_table.json、experiments/inv30/seqtable.py)。
leave-scenario-out: 評価する用事と同じ場面 (_1〜_3) は、依頼文の hash が表にある場合に除く。dev・test の用事は表に無いので何も除かない。
評価する用事のお手本は見ない。禁止や強制はしない (入力に足すだけ)。足した場面は self.shown に (アプリ、場面の id の一覧) で残る。
"""
import hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as Base

TABLE = json.load(open(os.path.join(os.path.dirname(__file__), "seq_table.json")))
TOP = 13
CALL = re.compile(r"show_api_descriptions\(\s*app_name\s*=\s*['\"](\w+)['\"]\s*\)")


def candidates(app, own_hash):
    own = next((k for k, s in TABLE.items() if own_hash in s["hashes"]), None)
    used = [k for k in TABLE if k != own]
    cnt = {}
    for k in used:
        for i, n in enumerate(TABLE[k]["apis"].get(app, [])):
            c = cnt.setdefault(n, [0, 0])
            c[0] += 1; c[1] += i
    names = sorted(cnt, key=lambda n: (-cnt[n][0], cnt[n][1], n))[:TOP]
    return names, used


class Variant(Base):
    name = "pager_h23_seq"
    layer = "言語 (一覧を最後までめくる + 答えの形を決める + 似た用事の道具の並びを一覧の隣へ)"
    about = "pager_h23 に、一覧を読んだアプリの、似た用事の道具の並び (最大 13 個、選ぶのはモデル) を足す (I17-A)"
    task_hash = None

    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.shown = []

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    self.task_hash = hashlib.sha1(hits[-1].strip().encode()).hexdigest()[:12]
        return super().rewrite_messages(messages)

    def rewrite_code(self, code):
        out = super().rewrite_code(code)
        adds = []
        for app in dict.fromkeys(CALL.findall(code)):
            names, used = candidates(app, self.task_hash)
            if names:
                self.shown.append((app, used))
                adds.append("print(%r)" % ("Tools used in similar tasks on the %s app (most common first): %s" % (app, ", ".join(names))))
        return out + ("\n" + "\n".join(adds) if adds else "")
