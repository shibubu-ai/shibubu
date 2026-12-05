"""H23 の決め方を替えた形 pager_h23m (spec 2 の頼み、2026-12-01 17:00Z、KV 2b が書いた)。

pager_h23 は「答えが要る用事か」を機械の規則 (experiments/h23/answer_kind.py の kind_v2) で読む。
pager_h23m はそこだけを、同じ 4B に 1 回だけ聞く: 「この依頼は答えを返す用事か。yes / no」。no なら答えを外して
complete_task を呼ぶ (pager_h23 のやる用事と同じ扱い)。ほかは pager_h23 と同じ。
聞くのは依頼文が最初に見えたとき 1 回 (依頼文だけで決まるので、complete_task の直前に聞くのと材料は同じ)。温度 0、思考なし。
読んだ結果は環境変数 H23M_LOG の jsonl に、依頼文のハッシュと読み (文面は書かない) を残す。
"""
import hashlib, json, os, re, sys
sys.path.insert(0, os.path.dirname(__file__))
from pager_h23 import Variant as H23

QUESTION = ("Here is a request a user gave to an assistant that operates apps on their behalf.\n\nRequest: {task}\n\n"
            "Does this request ask the assistant to return an answer (a piece of information, such as a name, number, "
            "or list) to the user? If it only asks the assistant to perform actions, the answer is no.\n"
            "Reply with exactly one word: yes or no.")

# 言い直し (spec 2 の頼み、2026-12-01 23:58Z。1 回だけ決めた。結果を見て直さない)。環境変数 H23M_Q=v2 で使う
QUESTION_V2 = ("Here is a request a user gave to an assistant that operates apps on their behalf.\n\nRequest: {task}\n\n"
               "After finishing this request, does the assistant have to hand a value (such as a name, a number, or a list) back "
               "to the user? If the request is finished by only performing actions in the apps, the answer is no.\n"
               "Reply with exactly one word: yes or no.")
if os.environ.get("H23M_Q") == "v2":
    QUESTION = QUESTION_V2


class Variant(H23):
    name = "pager_h23m"
    layer = "言語 (一覧を最後までめくる) + モデル (答えが要る用事かを 1 回だけ読む)"
    about = "pager_h23 の「答えが要る用事か」の読みを、機械の規則ではなく同じモデルに 1 回だけ聞く形にした"
    _asked = {}

    def rewrite_messages(self, messages):
        for m in messages:
            if m.get("role") == "user" and isinstance(m.get("content"), str):
                hits = re.findall(r"^Task: (.+)$", m["content"], re.M)
                if hits:
                    task = hits[-1]
                    h = hashlib.sha1(task.encode()).hexdigest()[:12]
                    if h not in self._asked:
                        try:
                            r = self.e.chat([{"role": "user", "content": QUESTION.format(task=task)}], max_tokens=4, temperature=0)
                            said = (r["choices"][0]["message"].get("content") or "").strip().lower()
                        except Exception as e:  # 聞けなければ規則に戻さず、答えを残す側 (何もしない) にする
                            said = "error:" + type(e).__name__
                        self._asked[h] = "answer" if said.startswith("yes") else "action" if said.startswith("no") else "answer"
                        if os.environ.get("H23M_LOG"):
                            with open(os.environ["H23M_LOG"], "a") as f:
                                f.write(json.dumps({"task_sha": h, "said": said, "kind": self._asked[h]}) + "\n")
                    self.kind = self._asked[h]
        return super(H23, self).rewrite_messages(messages)
