"""画面-2: GUI-vs-CLI の課題 (HF rebeccazzzz/gui-vs-cli, data/tasks.jsonl) を、モデルを回さずに
「確かめを道具だけで満たせるか」で分けて数える。課題の文面はリポジトリに写さない。出すのは件数だけ。

使い方: python3 count_guicli.py ~/w/data/guicli/tasks.jsonl
決まりは README.md に書いた順 (先に決まり、後で数え)。"""
import json, sys, collections

# 確かめ 1 つずつの分類。キーは (アプリ, 確かめの名前)。アプリを "*" にするとそのアプリの残り全部。
# T1 = 保存されたファイル・設定・DB を、形式の分かった読み書きで直接作れる (XML, JSON, INI, SQLite, テキスト, zip の中の XML)
# T2 = ファイルだが、中身を作るにはアプリの CLI / headless や汎用 CLI (ffmpeg, ImageMagick など) で計算が要る
# T3 = 実行中のアプリの状態。画面ではなくアプリの API (CDP, UNO など) で届くはずだが、確かめる側の実装を見ていない
# S  = 画面でしか作れない
T2_APP = {  # アプリごとに T2 になる確かめ
    "audacity": lambda n: n.startswith("check-export-") or n == "export-info",
    "gimp": lambda n: n != "check-file-exists",
    "cloudcompare": lambda n: n not in ("check-file-exists",),
    "freecad": lambda n: n not in ("check-file-exists", "check-preference"),
    "krita": lambda n: n not in ("check-file-exists", "kritarc-get"),
    "libreoffice_calc": lambda n: n not in ("check-file-exists", "check-calc-pref"),
    "libreoffice_writer": lambda n: n not in ("check-file-exists", "check-file-saved"),
    "libreoffice_impress": lambda n: n not in ("check-file-exists", "check-registry-value", "check-registry-prop-exists"),
    "musescore3": lambda n: n in ("check-pdf-exists", "check-png-exists", "check-midi-has-notes", "check-musicxml-parts", "check-wav-duration"),
    "renderdoc": lambda n: n in ("check-rdc-valid", "check-rdc-version", "file-info"),
    "shotcut": lambda n: n.startswith("check-export-"),
}
T3 = {("chrome", "check-tab-open"), ("chrome", "check-element-exists"), ("chrome", "check-page-contains"),
      ("libreoffice_writer", "check-file-saved")}
S = set()  # 当てはまる確かめは見つからなかった
ORDER = {"T1": 0, "T2": 1, "T3": 2, "S": 3}


def classify(app, name):
    if (app, name) in S:
        return "S"
    if (app, name) in T3:
        return "T3"
    f = T2_APP.get(app)
    if f and f(name):
        return "T2"
    return "T1"


def main(path):
    tasks = [json.loads(l) for l in open(path)]
    per_check = collections.Counter()
    per_task = collections.Counter()
    per_app = collections.defaultdict(collections.Counter)
    nchk = []
    for t in tasks:
        cs = [classify(t["app"], v["command"].split()[0]) for v in t["verification"]]
        nchk.append(len(cs))
        per_check.update(cs)
        worst = max(cs, key=ORDER.get) if cs else "S"
        per_task[worst] += 1
        per_app[t["app"]][worst] += 1
    n = len(tasks)
    print(f"課題 {n} 件、確かめ {sum(nchk)} 個 (1 件あたり中央値 {sorted(nchk)[n // 2]})")
    print("確かめ 1 個ずつ:", dict(per_check))
    print("課題 (いちばん重い確かめで決める):", {k: f"{v} ({100 * v / n:.1f}%)" for k, v in sorted(per_task.items(), key=lambda kv: ORDER[kv[0]])})
    print("アプリごと:")
    for a in sorted(per_app):
        c = per_app[a]
        print(f"  {a:20s} " + "  ".join(f"{k} {c.get(k, 0)}" for k in ORDER))


if __name__ == "__main__":
    main(sys.argv[1])
