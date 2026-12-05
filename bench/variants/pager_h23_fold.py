"""Q2 (SPEC 20 章) の腕: 古い結果を、番地つきの 1 行の札に畳む (AppWorld)。pager_h23 に重ねる。

道具の結果 (コードを実行した出力) は言語が番地つきで持つ。番地は、その用事で何番目の出力か (1 から)。
モデルに渡す会話では、新しい方から 3 つより古い出力を 1 行の札に替える:
  [folded by the runtime: output #4, list of 37 × dict {id, title, ...}, 5120 characters. print(unfold(4)) shows it again.]
モデルがコードの中で unfold(番地) を呼ぶと、言語が中身をそのまま返す (引き戻し)。API の呼び出しは足さない。
畳むのは 300 字より長い出力だけ (札より短い物は畳んでも得がない)。指示文と用事の文、お手本の会話は畳まない。
決まり (回す前。spec): 3 往復より古い結果を畳む。数える物は、合否、文脈あふれ、文脈に載る量、引き戻しの回数、秒、読み直したトークン。
注意: 前の文脈を書き換えるので、畳む位置から後ろは KV の使い回しが切れて読み直しになる (混成モデルでは必ず)。
畳んだ数と引き戻しの数は FOLD_LOG (既定 ~/w/lang-runs/fold_log.jsonl) に 1 往復 1 行で書く (用事の文面は書かない。用事は文の長さと頭のハッシュで分ける)。
"""
import ast, hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as PagerH23

KEEP, MIN = 3, 300
NOTE = ("\n\nNote from the runtime: outputs older than the last %d are folded to one line with a number. "
        "Calling unfold(n) in your code returns the full text of output #n." % KEEP)
OUT = re.compile(r"^Output:\n```\n(.*)```\s*$", re.S)
LOG = os.environ.get("FOLD_LOG", os.path.expanduser("~/w/lang-runs/fold_log.jsonl"))


def shape(v, depth=0):
    if isinstance(v, dict):
        return "dict" if depth >= 1 else "dict {" + ", ".join(map(str, list(v)[:12])) + "}"
    if isinstance(v, (list, tuple)):
        return "list of %d" % len(v) + (" × " + shape(v[0], depth) if v else "")
    return type(v).__name__


def describe(text):
    t = text.strip()
    for load in (json.loads, ast.literal_eval):
        try:
            return shape(load(t))
        except Exception:
            pass
    return "text starting %r" % t[:40]


class Variant(PagerH23):
    name = "pager_h23_fold"
    layer = "言語 (古い結果を番地つきの札に畳む)"
    about = "pager_h23 に加え、3 往復より古い出力を 1 行の札に畳み、unfold(番地) で引き戻せる (SPEC 20 章 Q2)"

    def __init__(self, engine):
        super().__init__(engine)
        self.store, self.task = {}, ""

    def rewrite_messages(self, messages):
        messages = super().rewrite_messages(messages)
        start = 0
        for i, m in enumerate(messages):
            if m.get("role") == "user" and isinstance(m.get("content"), str) and re.search(r"^Task: ", m["content"], re.M):
                start = i
        if start < len(messages) and NOTE not in messages[start]["content"]:
            messages[start]["content"] = messages[start]["content"].rstrip() + NOTE + "\n\n"
        task = re.findall(r"^Task: (.+)$", messages[start]["content"], re.M)
        self.task = hashlib.sha1(task[-1].encode()).hexdigest()[:10] if task else ""
        outs = [i for i in range(start + 1, len(messages))
                if messages[i].get("role") == "user" and isinstance(messages[i].get("content"), str) and OUT.match(messages[i]["content"])]
        self.store = {}
        folded = chars_folded = chars_all = 0
        for k, i in enumerate(outs, 1):
            body = OUT.match(messages[i]["content"]).group(1)
            self.store[k] = body
            chars_all += len(body)
            if k <= len(outs) - KEEP and len(body) > MIN:
                tag = "[folded by the runtime: output #%d, %s, %d characters. print(unfold(%d)) shows it again.]" % (k, describe(body), len(body), k)
                messages[i]["content"] = "Output:\n```\n" + tag + "\n```\n\n"
                folded, chars_folded = folded + 1, chars_folded + len(body) - len(tag)
        self._log(ev="ask", outputs=len(outs), folded=folded, chars_all=chars_all, chars_saved=chars_folded)
        return messages

    def rewrite_code(self, code):
        pre = super().rewrite_code("")
        if "unfold" in code:
            ks = {int(x) for x in re.findall(r"unfold\(\s*(\d+)\s*\)", code)}
            give = {k: self.store[k] for k in (ks or self.store) if k in self.store}   # 番地が式なら全部渡す
            self._log(ev="unfold", asked=sorted(ks), given=len(give))
            pre += "\n_mur_folded = %r\ndef unfold(n):\n    return _mur_folded.get(int(n), 'There is no output #%%s.' %% n)\n" % (give,)
        return pre + code

    def _log(self, **rec):
        try:
            os.makedirs(os.path.dirname(LOG), exist_ok=True)
            with open(LOG, "a") as f:
                f.write(json.dumps(dict(task=self.task, **rec)) + "\n")
        except Exception:
            pass
