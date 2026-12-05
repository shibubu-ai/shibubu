"""計測 12 の自前課題を作る。計測 7 と同じ「架空の設定ファイルから値を抜き出す」を、文書の数を 2〜6 に増やし、問題数も増やす。
道具の結果が複数のファイルに分かれている場面: read_file を何回か呼んで、それぞれの結果が文書 1 つになる。

- extract: 1 つの文書の中にある値を聞く (計測 7 と同じ型)
- hop:     2 つの文書をまたぐ (担当表で担当者からサービスを引き、設定ファイルでそのポートを引く)

問題ごとに文書の中身を変える (問題をまたいで同じ KV を使い回さない)。
調整用 dev と評価用 test を、問題 id のハッシュで固定して分ける (約 25% が dev)。"""
import hashlib, json, random

random.seed(8)
NAMES = ["billing", "auth", "search", "mailer", "storage", "gateway", "metrics", "scheduler", "payments", "profile",
         "inventory", "shipping", "reports", "chat", "media", "notify", "audit", "catalog", "pricing", "ledger",
         "cache", "queue", "backup", "export", "import", "geo", "ads", "feed", "rank", "translate",
         "billing2", "vault", "kiosk", "relay", "tracker", "survey", "wiki", "forum", "sandbox", "router"]
PEOPLE = ["Sato", "Kim", "Lopez", "Okafor", "Ivanova", "Chen", "Muller", "Rossi", "Nakamura", "Singh", "Haddad", "Novak",
          "Dubois", "Kowalski", "Silva", "Andersen", "Moreau", "Tanaka", "Ozturk", "Ahmed"]
HEAD = ("<|im_start|>system\nYou are a helpful assistant. Tools: read_file(path).<|im_end|>\n"
        "<|im_start|>user\nOpen the config files<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
        "read_file \"/etc/services/*\"<|im_end|>\n<|im_start|>user\nResults:\n")


def split_of(pid):
    return "dev" if int(hashlib.sha1(pid.encode()).hexdigest(), 16) % 4 == 0 else "test"


def conf(tag, rows):
    return "# %s\n" % tag + "\n".join("[%s]\nport = %d\nowner = %s\nversion = %s\nenabled = true\n" % (r["svc"], r["port"], r["owner"], r["ver"]) for r in rows) + "\n"


def tail(q):
    return "\n%s Answer with the value only.<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" % q


def extract(pid, ndocs, per_doc):
    svcs = random.sample(NAMES, ndocs * per_doc)
    rows = [{"svc": s, "port": random.randint(2000, 9999), "owner": random.choice(PEOPLE),
             "ver": "%d.%d.%d" % (random.randint(1, 9), random.randint(0, 20), random.randint(0, 40))} for s in svcs]
    docs = [conf("services-%d.conf" % i, rows[i * per_doc:(i + 1) * per_doc]) for i in range(ndocs)]
    which = random.randrange(ndocs)
    r = random.choice(rows[which * per_doc:(which + 1) * per_doc])
    k = random.choice(["port", "owner", "ver"])
    word = {"port": "port", "owner": "owner", "ver": "version"}[k]
    return {"id": pid, "split": split_of(pid), "kind": "extract", "ndocs": ndocs, "doc_index": which,
            "head": HEAD, "docs": docs, "tail": tail("What is the %s of the %s service?" % (word, r["svc"])), "answer": str(r[k])}


def hop(pid, ndocs, per_doc):
    # 1 つ目の文書は担当表 (人 -> サービス)、残りは設定ファイル。担当表の人は 1 人 1 サービス
    svcs = random.sample(NAMES, (ndocs - 1) * per_doc)
    rows = [{"svc": s, "port": random.randint(2000, 9999), "owner": "-", "ver": "%d.%d.%d" % (random.randint(1, 9), random.randint(0, 20), random.randint(0, 40))} for s in svcs]
    people = random.sample(PEOPLE, min(len(PEOPLE), per_doc))
    lead = random.sample(rows, len(people))
    roster = "# oncall.csv\nperson,service\n" + "".join("%s,%s\n" % (p, r["svc"]) for p, r in zip(people, lead))
    docs = [roster] + [conf("services-%d.conf" % i, rows[i * per_doc:(i + 1) * per_doc]) for i in range(ndocs - 1)]
    i = random.randrange(len(people))
    return {"id": pid, "split": split_of(pid), "kind": "hop", "ndocs": ndocs, "doc_index": -1,
            "head": HEAD, "docs": docs, "tail": tail("What is the port of the service that %s is on call for?" % people[i]), "answer": str(lead[i]["port"])}


out = []
for ndocs, per_doc, n in ((2, 15, 80), (4, 8, 80), (6, 5, 80)):
    for j in range(n):
        out.append(extract("x%d_%03d" % (ndocs, j), ndocs, per_doc))
for ndocs, per_doc, n in ((3, 10, 60),):
    for j in range(n):
        out.append(hop("h%d_%03d" % (ndocs, j), ndocs, per_doc))
with open("tasks.jsonl", "w") as f:
    for r in out:
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
print(len(out), "problems;", sum(r["split"] == "dev" for r in out), "dev")
