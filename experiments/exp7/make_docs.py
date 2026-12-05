"""計測 7 の文書と質問を作る。架空のサービス一覧 (ポート、担当、版) で、質問の答えは文書の中にしかない。"""
import json, random, sys
random.seed(7)
names = ["billing", "auth", "search", "mailer", "storage", "gateway", "metrics", "scheduler", "payments", "profile",
         "inventory", "shipping", "reports", "chat", "media", "notify", "audit", "catalog", "pricing", "ledger",
         "cache", "queue", "backup", "export", "import", "geo", "ads", "feed", "rank", "translate"]
people = ["Sato", "Kim", "Lopez", "Okafor", "Ivanova", "Chen", "Muller", "Rossi", "Nakamura", "Singh", "Haddad", "Novak"]
def make(n, tag, nq=10):
    rows = []
    for s in names[:n]:
        rows.append({"svc": s, "port": random.randint(2000, 9999), "owner": random.choice(people), "ver": "%d.%d.%d" % (random.randint(1, 9), random.randint(0, 20), random.randint(0, 40))})
    doc = "# services.conf\n" + "\n".join("[%s]\nport = %d\nowner = %s\nversion = %s\nenabled = true\n" % (r["svc"], r["port"], r["owner"], r["ver"]) for r in rows)
    qs = []
    for r in [random.choice(rows) for _ in range(nq)]:
        k = random.choice(["port", "owner", "ver"])
        word = {"port": "port", "owner": "owner", "ver": "version"}[k]
        qs.append({"q": "What is the %s of the %s service? Answer with the value only." % (word, r["svc"]), "a": str(r[k])})
    open("doc_%s.txt" % tag, "w").write(doc)
    open("q_%s.txt" % tag, "w").write("\n".join(q["q"] for q in qs) + "\n")
    json.dump(qs, open("q_%s.json" % tag, "w"), indent=1)
make(6, "short"); make(30, "long")
for i in range(3):
    make(30, "long%d" % i, 20)
prefix = ("<|im_start|>system\nYou are a helpful assistant. Tools: read_file(path).<|im_end|>\n"
          "<|im_start|>user\nOpen /etc/services.conf<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
          "read_file \"/etc/services.conf\"<|im_end|>\n<|im_start|>user\nResult: ")
open("prefix.txt", "w").write(prefix)

# 2 つの文書 (別々のサービス) に分かれた結果。質問は両方から混ぜる
def make_pair(tag, nq=20):
    allq = []
    for half, sl in (("a", slice(0, 15)), ("b", slice(15, 30))):
        rows = []
        for s in names[sl]:
            rows.append({"svc": s, "port": random.randint(2000, 9999), "owner": random.choice(people), "ver": "%d.%d.%d" % (random.randint(1, 9), random.randint(0, 20), random.randint(0, 40))})
        doc = "# services-%s.conf\n" % half + "\n".join("[%s]\nport = %d\nowner = %s\nversion = %s\nenabled = true\n" % (r["svc"], r["port"], r["owner"], r["ver"]) for r in rows) + "\n"
        open("doc_%s_%s.txt" % (tag, half), "w").write(doc)
        for r in [random.choice(rows) for _ in range(nq // 2)]:
            k = random.choice(["port", "owner", "ver"])
            word = {"port": "port", "owner": "owner", "ver": "version"}[k]
            allq.append({"q": "What is the %s of the %s service? Answer with the value only." % (word, r["svc"]), "a": str(r[k])})
    random.shuffle(allq)
    open("q_%s.txt" % tag, "w").write("\n".join(q["q"] for q in allq) + "\n")
    json.dump(allq, open("q_%s.json" % tag, "w"), indent=1)
for i in range(2):
    make_pair("pair%d" % i)
