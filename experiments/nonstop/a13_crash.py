"""A13 の途中で落ちる版 (SPEC 14 章 A13、A5。モデルなしの仕組みの試験)。

お手本の解を 1 つのコードの塊として流し、塊の途中、k 番目の「状態を変える呼び出し」の所でプロセスを本当に落とす
(os._exit)。外のサービスは落ちても状態が残るので、戻すときは落ちた瞬間の状態 (書き込み前の save_state) から始める。
戻ったあと、落ちた塊をそのまま流し直す (今の A5 が道具の側でできる一番素朴な戻り方)。

落ちる所は 2 種類:
  before  k 番目の書き込みの直前 (写しと記録の「出す」は済み、送っていない)。1..k-1 は反映済み
  after   k 番目の書き込みが反映された直後、記録に「済んだ」を書く前 (返事を失った)。1..k は反映済み

戻り方 (腕):
  naive   塊を流し直すだけ
  replay  読みも含めて、落ちる前の呼び出しを記録の順に再生する (同じ鍵が同じ順で来る間は記録の返事を返し、一度ずれたら
          本物に送る)。書き込みの直前の状態が変わっていても、流し直したコードは落ちる前と同じ値を見る
  replay_q replay に加えて、返事を失った書き込み (出したが済んだが無い) にだけ、1 回問い合わせる。反映済みなら送らない
          (AppWorld では、書き込み前の写しと今の状態の比べで代える。本物では読み 1 回)
  a13     状態を変える呼び出しの前に、呼び出しの記録 (仕事の側の WAL) を引く。同じ鍵 (アプリ、API、引数。access_token は
          除く) の「済んだ」があれば、送らずに記録の返事を返す。「出した」だけで「済んだ」がないもの (after) は判定できない
          ので送る (二重になり得る数として数える)。API の呼び出しは足さない (読みで確かめない)

数えるもの: 二重に届いた書き込み (落ちる前に反映済みのものと同じ鍵の書き込みが、戻ったあとに実際に送られた数)、
戻ったあとに送った API の数、採点の合否、写しの時間と大きさ。

  python3 a13_crash.py --split train dev --out runs/a13/a13.jsonl
"""
import argparse, hashlib, json, os, shutil, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
EXP = "a13_crash"


def key_of(app, api, kw):
    data = {k: v for k, v in kw.items() if k != "access_token"}
    return app + "." + api + ":" + json.dumps(data, sort_keys=True, default=str)


def is_write(app, api, method):
    # login は認証だけ (二重でも害がない) なので数えない
    return method != "GET" and app != "api_docs" and api != "login" and not (app == "supervisor" and api == "complete_task")


def method_of(app, api):
    import h11_gate as G
    d = G.doc(app, api)
    return (d or {}).get("method", "?").upper()


def dir_size(p):
    return sum(os.path.getsize(os.path.join(r, f)) for r, _, fs in os.walk(p) for f in fs)


def same_tree(x, y):
    import filecmp
    fx = sorted(os.path.relpath(os.path.join(r, f), x) for r, _, fs in os.walk(x) for f in fs)
    fy = sorted(os.path.relpath(os.path.join(r, f), y) for r, _, fs in os.walk(y) for f in fs)
    return fx == fy and all(filecmp.cmp(os.path.join(x, f), os.path.join(y, f), shallow=False) for f in fx)


def unguard(g):
    """SafetyGuard.disable から faulthandler.enable を除いたもの (execute の中では標準エラーが差し替わっていて落ちる)。"""
    from appworld.common.safety_guard import DISALLOWED_MODULE_TO_FUNCTION_NAMES
    for mod, names in DISALLOWED_MODULE_TO_FUNCTION_NAMES.items():
        for n in names:
            f = g.name_to_function.get(mod + "." + n)
            if f is not None:
                setattr(g.module_by_path(mod), n, f)


def code_of(world):
    return world.task.ground_truth.compiled_solution_code + "\nsolution(apis, requester)"


def run_phase(a):
    """1 つのプロセスで 1 段を回す。phase = probe (落とさずに数える) / crash (k で落とす) / recover (戻して流し直す)。"""
    from appworld import AppWorld
    d = a.dir
    os.makedirs(d, exist_ok=True)
    wal_path = os.path.join(d, "wal.jsonl")
    world = AppWorld(task_id=a.task, experiment_name=EXP + "_" + a.phase, random_seed=100, raise_on_extra_parameters=True,
                     load_ground_truth=True, ground_truth_mode="full")
    if a.phase == "recover":  # 落ちた瞬間の外の状態から始める
        dst = os.path.join(world.output_checkpoints_directory, "truth")
        shutil.rmtree(dst, ignore_errors=True)
        shutil.copytree(os.path.join(d, "truth"), dst)
        world.load_state("truth")
    wal = []
    pos = [0]
    if a.phase == "recover" and os.path.exists(wal_path):
        wal = [json.loads(x) for x in open(wal_path) if x.strip()]
    ends = {r["n"] for r in wal if r["ev"] == "done"}
    pending = next((r["key"] for r in wal if r["ev"] == "intent" and r["n"] not in ends), None)  # 出したが済んだが無い
    log = [r for r in wal if r["ev"] in ("read", "done")]  # 済んだ呼び出しの順の記録 (再生の腕)
    done = {}  # 鍵 -> 記録の返事の列 (同じ鍵が何度も済んでいれば、その回数だけ使える)
    for r in wal:
        if r["ev"] == "done":
            done.setdefault(r["key"], []).append(r["resp"])
    applied = {}  # 落ちる前に反映済みの書き込みの鍵 -> 回数 (外の真実。after の k を含む)
    if a.phase == "recover":
        applied = json.load(open(os.path.join(d, "applied.json")))
    real = world.requester.request
    st = dict(writes=0, sent=0, sent_writes=0, from_record=0, dup=0, ambiguous_sent=0, save_s=0.0, save_bytes=0, errors=0, dup_apis=[])
    wal_f = open(wal_path, "a") if a.phase != "recover" else None
    applied_now = {}
    applied_left = dict(applied)

    def request(_app_name, _api_name, *args, **kw):
        # 写しと記録は OS の層の仕事なので、AppWorld の砂場 (書き込みと os._exit を止める) の外で行う
        if a.phase == "crash" or a.arm == "replay_q":
            unguard(world.safety_guard)
            try:
                return _request(_app_name, _api_name, *args, **kw)
            finally:
                world.safety_guard.enable()
        return _request(_app_name, _api_name, *args, **kw)

    def _request(_app, _api, *args, **kw):
        m = method_of(_app, _api)
        w = is_write(_app, _api, m)
        k = key_of(_app, _api, kw)
        if a.phase == "recover" and a.arm == "replay_q" and w and pos[0] >= len(log) and not st.get("asked") and pending == k:
            # 返事を失った書き込み: 1 回だけ問い合わせて、反映済みなら送らない (問い合わせは、ここでは書き込み前の写しと
            # 今の状態の比べで代える。本物のサービスでは読み 1 回。返事の中身は無いので、決まった文を返す)
            st["asked"] = 1
            st["queries"] = st.get("queries", 0) + 1
            if os.path.exists(os.path.join(d, "pre")) and not same_tree(os.path.join(d, "pre"), os.path.join(d, "truth")):
                st["writes"] += 1
                st["from_query"] = 1
                return {"message": "Already applied (checked by the OS after a crash)."}
        if a.phase == "recover" and a.arm in ("replay", "replay_q") and pos[0] < len(log) and log[pos[0]]["key"] == k:
            # 記録の順に同じ呼び出しが来る間は、読みも書きも記録の返事を返す (落ちる前の続きを再生する)
            r = log[pos[0]]
            pos[0] += 1
            if w:
                st["writes"] += 1
                st["from_record"] += 1
            return json.loads(r["resp"])
        if a.phase == "recover" and a.arm in ("replay", "replay_q"):
            pos[0] = len(log) + 1  # 一度ずれたら、あとは本物に送る
        if not w:
            st["sent"] += 1
            r = real(_app, _api, *args, **kw)
            if a.phase == "crash":
                wal_f.write(json.dumps(dict(ev="read", key=k, resp=json.dumps(r, default=str))) + "\n")
            return r
        st["writes"] += 1
        n = st["writes"]
        if a.phase == "crash":
            t0 = os.times().elapsed  # AppWorld は中で時計を止めるので time は使わない
            world.save_state("pre")  # 書き込み前の写し (API を通らない)
            st["save_s"] += os.times().elapsed - t0
            st["save_bytes"] = max(st["save_bytes"], dir_size(os.path.join(world.output_checkpoints_directory, "pre")))
            wal_f.write(json.dumps(dict(ev="intent", n=n, key=k)) + "\n"); wal_f.flush(); os.fsync(wal_f.fileno())
            if a.kind == "before" and n == a.k:
                shutil.copytree(os.path.join(world.output_checkpoints_directory, "pre"), os.path.join(d, "truth"))
                json.dump(applied_now, open(os.path.join(d, "applied.json"), "w"))
                json.dump(st, open(os.path.join(d, "crash_stats.json"), "w"))
                os._exit(137)
        if a.phase == "recover" and a.arm == "a13":
            if done.get(k):
                st["from_record"] += 1
                return json.loads(done[k].pop(0))
            if any(r["ev"] == "intent" and r["key"] == k for r in wal):
                st["ambiguous_sent"] += 1
        st["sent"] += 1
        st["sent_writes"] += 1
        if applied_left.get(k, 0) > 0:  # 落ちる前に反映済みの書き込みを、もう一度送った
            applied_left[k] -= 1
            st["dup"] += 1
            st["dup_apis"].append(_app + "." + _api)
        try:
            r = real(_app, _api, *args, **kw)
        except Exception:
            st["errors"] += 1
            raise
        applied_now[k] = applied_now.get(k, 0) + 1
        if a.phase == "crash":
            if a.kind == "after" and n == a.k:  # 反映された直後、「済んだ」を書く前に落ちる
                shutil.copytree(os.path.join(world.output_checkpoints_directory, "pre"), os.path.join(d, "pre"))
                world.save_state("post")
                shutil.copytree(os.path.join(world.output_checkpoints_directory, "post"), os.path.join(d, "truth"))
                json.dump(applied_now, open(os.path.join(d, "applied.json"), "w"))
                json.dump(st, open(os.path.join(d, "crash_stats.json"), "w"))
                os._exit(137)
            wal_f.write(json.dumps(dict(ev="done", n=n, key=k, resp=json.dumps(r, default=str))) + "\n")
            wal_f.flush(); os.fsync(wal_f.fileno())
        return r

    world.requester.request = request
    out = world.execute(code_of(world))
    world.requester.request = real
    ev = world.evaluate()
    st.update(success=bool(ev.success), tests="%d/%d" % (ev.pass_count, ev.num_tests), completed=world.task_completed(),
              exc="Traceback" in out or "Exception" in out[-400:], save_s=round(st["save_s"], 3))
    json.dump(st, open(os.path.join(d, a.phase + ("_" + a.arm if a.arm else "") + ".json"), "w"))
    try:
        world.close()
    except Exception:
        pass
    sys.stdout.flush()
    os._exit(0)


def sub(args):
    return subprocess.run([sys.executable, os.path.abspath(__file__), "phase"] + args, cwd=os.getcwd(),
                          capture_output=True, text=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("cmd", choices=["run", "phase"])
    p.add_argument("--split", nargs="*", default=["train", "dev"])
    p.add_argument("--work", default="/root/w/a13")
    p.add_argument("--out", default=os.path.join(HERE, "runs", "a13", "a13.jsonl"))
    p.add_argument("--limit", type=int, default=0)
    # phase の引数
    p.add_argument("--task"); p.add_argument("--phase"); p.add_argument("--dir"); p.add_argument("--k", type=int, default=0)
    p.add_argument("--kind", default=""); p.add_argument("--arm", default="")
    a = p.parse_args()
    if a.cmd == "phase":
        return run_phase(a)
    from appworld.task import load_task_ids
    ids = [t for s in a.split for t in load_task_ids(s)]
    if a.limit:
        ids = ids[: a.limit]
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    seen = set()
    if os.path.exists(a.out):
        seen = {(json.loads(x)["id"], json.loads(x)["kind"]) for x in open(a.out) if x.strip()}
    for tid in ids:
        base = os.path.join(a.work, tid)
        probe = os.path.join(base, "probe")
        if not os.path.exists(os.path.join(probe, "probe.json")):
            shutil.rmtree(probe, ignore_errors=True)
            r = sub(["--task", tid, "--phase", "probe", "--dir", probe])
            if not os.path.exists(os.path.join(probe, "probe.json")):
                print("probe failed", tid, r.stderr[-300:]); continue
        pr = json.load(open(os.path.join(probe, "probe.json")))
        W = pr["writes"]
        if W == 0:
            continue
        h = int(hashlib.sha256((tid + "a13").encode()).hexdigest(), 16)
        k = 1 + h % W  # 落とす書き込みの番号。用事の番号のハッシュで決める
        for kind in ("before", "after"):
            if (tid, kind) in seen:
                continue
            d = os.path.join(base, kind)
            shutil.rmtree(d, ignore_errors=True)
            os.makedirs(d)
            sub(["--task", tid, "--phase", "crash", "--dir", d, "--k", str(k), "--kind", kind])
            if not os.path.exists(os.path.join(d, "truth")):
                print("no crash", tid, kind); continue
            cs = json.load(open(os.path.join(d, "crash_stats.json")))
            row = dict(id=tid, kind=kind, W=W, k=k, probe_success=pr["success"], probe_api=pr["sent"],
                       save_s_per_write=round(cs["save_s"] / max(1, cs["writes"]), 3), save_bytes=cs["save_bytes"],
                       applied_before_crash=sum(json.load(open(os.path.join(d, "applied.json"))).values()))
            for arm in ("naive", "a13", "replay", "replay_q"):
                sub(["--task", tid, "--phase", "recover", "--dir", d, "--arm", arm])
                f = os.path.join(d, "recover_%s.json" % arm)
                rr = json.load(open(f)) if os.path.exists(f) else {}
                row[arm] = {x: rr.get(x) for x in ("success", "tests", "dup", "sent", "sent_writes", "from_record",
                                                   "ambiguous_sent", "errors", "exc", "dup_apis", "queries", "from_query")}
            with open(a.out, "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
