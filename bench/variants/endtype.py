"""W16 腕 3 (H10): 終わりの申告の形を型で決める (AppWorld)。

AppWorld の用事には、答えを返す用事 (「何曲あるか」) と、操作だけの用事 (「メールを送って」) がある。
4B は、答えが要るのに答えなしで終わったり、操作だけの用事に答えを付けたりする。
用事の最初に 1 回だけ、モデル自身に「答えを返す用事か、操作だけか」を 2 択で選ばせ (文法で 2 語に縛る)、
その型に合わない complete_task は実行に回さず、OS が型に合わせる:
  - 答えの型なのに answer がない → 実行せず「この用事は答えが要る」と知らせる
  - 操作の型なのに answer がある → answer を外して実行する
用事の文面は使わない (モデルが選ぶ)。道具ごとの決め打ちもしない。
"""
import ast, hashlib, json, os, sys, urllib.request
sys.path.insert(0, os.path.dirname(__file__))
from shape import Variant as Shape

ASK = ("Before you start: does this task ask you to report an answer (for example a number, a name or a list), "
       "or does it only ask you to perform actions? Reply with one word: answer or action.")


class _End(ast.NodeTransformer):
    def __init__(self, kind):
        self.kind, self.blocked = kind, False

    def visit_Call(self, node):
        self.generic_visit(node)
        f = node.func
        if isinstance(f, ast.Attribute) and f.attr == "complete_task":
            has = any(k.arg == "answer" for k in node.keywords) or bool(node.args)
            failing = any(k.arg == "status" for k in node.keywords)
            if self.kind == "answer" and not has and not failing:
                self.blocked = True
                return ast.parse('print("[Runtime: this task asks for an answer. Call apis.supervisor.complete_task(answer=<your answer>).]")').body[0].value
            if self.kind == "action" and has:
                node.keywords = [k for k in node.keywords if k.arg != "answer"]
                node.args = []
        return node


class Variant(Shape):
    name = "endtype"
    layer = "言語 (終わりの申告の型)"
    about = "W16 腕 3: 用事の最初に答えの型か操作の型かをモデルに 2 択で選ばせ、合わない complete_task を OS が型に合わせる"

    def __init__(self, engine):
        super().__init__(engine)
        self._kind, self._cur = {}, None

    def rewrite_messages(self, messages):
        users = [m for m in messages if m.get("role") == "user"]
        if not users:
            return messages
        # 用事を見分ける鍵: 指示文の後の最初の「用事」の発言 (公式の指示文は手本の会話の後に本当の用事が来る)
        tasks = [u["content"] for u in users if "Task:" in (u.get("content") or "")]
        key = hashlib.sha1((tasks[-1] if tasks else users[0]["content"]).encode()).hexdigest()
        if key not in self._kind:
            # その用事の最初の往復で 1 回だけ聞く (前置きは使い回されるので、読むのはほぼ質問の分だけ)
            body = {"messages": messages + [{"role": "user", "content": ASK}], "max_tokens": 2, "temperature": 0,
                    "grammar": 'root ::= "answer" | "action"'}
            req = urllib.request.Request(self.e.url + "/v1/chat/completions", data=json.dumps(body).encode(),
                                         headers={"Content-Type": "application/json"})
            try:
                with urllib.request.urlopen(req, timeout=3600) as r:
                    self._kind[key] = json.loads(r.read())["choices"][0]["message"]["content"].strip()
            except Exception:
                self._kind[key] = ""
            if os.environ.get("ENDTYPE_LOG"):  # 型の選びが外れたかを、あとで用事の正解と突き合わせる
                with open(os.environ["ENDTYPE_LOG"], "a") as f:
                    f.write(json.dumps({"key": key, "kind": self._kind[key]}) + "\n")
        self._cur = key
        return messages

    def rewrite_code(self, code):
        kind = self._kind.get(self._cur, "")
        if kind not in ("answer", "action") or "complete_task" not in code:
            return code
        try:
            tree = ast.parse(code)
        except SyntaxError:
            return code
        return ast.unparse(_End(kind).visit(tree))
