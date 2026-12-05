"""ベンチごとの設定 (bench/configs/<名前>.json、持ち主は OWNERS)。計測器は回す前に設定のハッシュと main の commit を run 行に書く。
照合: (1) 実際に使った値 (actual) が、設定 (分類ごとの上書きを当てた後) と合うか。(2) 取り込み時に、run のハッシュが main の現在のハッシュと同じか。
合わなければ「別設定」で無効 (互換の登録 compatible_hashes は例外)。設定の値が null の項目は照合しない (持ち主が埋める)。"""
import hashlib, json, os, subprocess

from .meter import REPO

DIR = os.path.join(REPO, "bench", "configs")


def _path(name, d=None):
    return os.path.join(d or DIR, name + ".json")


def load(name, d=None):
    with open(_path(name, d)) as f:
        return json.load(f)


def load_main(name):
    """origin/main にある設定 (無ければ作業木のもの)。照合の正は main。"""
    try:
        o = subprocess.run(["git", "-C", REPO, "show", "origin/main:bench/configs/%s.json" % name], capture_output=True, text=True, timeout=30)
        if o.returncode == 0 and o.stdout.strip(): return json.loads(o.stdout)
    except Exception:
        pass
    return load(name)


def config_hash(cfg):
    """settings (上書きを含む全部) の正規化した JSON の sha1 先頭 10 文字。owner や note を変えてもハッシュは変わらない。"""
    return hashlib.sha1(json.dumps(cfg["settings"], sort_keys=True, ensure_ascii=False).encode()).hexdigest()[:10]


def resolve(cfg, category=""):
    s = {k: v for k, v in cfg["settings"].items() if k != "category_overrides"}
    s.update((cfg["settings"].get("category_overrides") or {}).get(category, {}))
    return s


def compare(cfg, category, actual):
    """actual = runner が実際に使った値 {"ctx": .., "threads": .., "gen_timeout": .., "max_tokens": ..}。戻り値 = ずれの一覧 (空なら合う)。"""
    exp = resolve(cfg, category); diffs = []
    for k in cfg.get("required_actual", []):
        if k not in (actual or {}) or actual[k] is None:
            diffs.append("%s が未記録" % k)
    for k, v in (actual or {}).items():
        if k in exp and exp[k] is not None and exp[k] != v:
            diffs.append("%s: 設定 %s、実際 %s" % (k, exp[k], v))
    return diffs


def status(head, cfg_loader=None):
    """run 行の設定の照合。戻り値 (None=未宣言 / True=合う / False=別設定, 理由)。"""
    name = head.get("config")
    if not name: return (None, "設定 (bench/configs) 未宣言")
    if head.get("config_match") is False: return (False, "設定の不一致: " + "; ".join(head.get("config_diffs") or ["?"]))
    try:
        cur = (cfg_loader or load_main)(name)
    except Exception as e:
        return (False, "main の設定を読めない: %r" % e)
    h = head.get("config_hash")
    if h != config_hash(cur) and h not in (cur.get("compatible_hashes") or []):
        return (False, "別設定 (run のハッシュ %s、main の現在 %s。互換の登録なし)" % (h, config_hash(cur)))
    return (True, "")
