#!/usr/bin/env python3
"""手元側: bench/ を非公開データセットに上げ、非公開の GPU (T4 x2) カーネルを走らせ、結果を取る。
  python3 bench/kaggle/run.py push <job.json>   データセット更新 + カーネル push
  python3 bench/kaggle/run.py wait              終わるまで待つ (5 分おき)
  python3 bench/kaggle/run.py pull [dir]        /kaggle/working/out を dir (既定 bench/kaggle/out) に取る
認証は ~/.kaggle/access_token (kaggle CLI 2.x)。データセットもカーネルも常に非公開で作る。"""
import json, os, shutil, subprocess, sys, tarfile, tempfile, time

HERE = os.path.dirname(os.path.abspath(__file__))
BENCH = os.path.dirname(HERE)
USER = os.environ.get("KAGGLE_USERNAME") or subprocess.run("kaggle config view | awk '/username/{print $3}'", shell=True, capture_output=True, text=True).stdout.strip()
DS_SLUG = os.environ.get("MURASAKI_DS", "murasaki-bench")
KN_SLUG = os.environ.get("MURASAKI_KN", "murasaki-bench-run")
DS = "%s/%s" % (USER, DS_SLUG)
KN = "%s/%s" % (USER, KN_SLUG)


def build_metadata(user, ds_slug=DS_SLUG, kn_slug=KN_SLUG):
    """非公開データセット/カーネル用メタデータを組み立てる（title と slug を一致させる）。"""
    ds_id = "%s/%s" % (user, ds_slug)
    kn_id = "%s/%s" % (user, kn_slug)
    ds_meta = {"title": ds_slug, "id": ds_id, "licenses": [{"name": "other"}]}
    kn_meta = {
        "id": kn_id,
        "title": kn_slug,
        "code_file": "kernel.py",
        "language": "python",
        "kernel_type": "script",
        "is_private": True,
        "enable_gpu": True,
        "enable_internet": True,
        "dataset_sources": [ds_id],
        "competition_sources": [],
        "kernel_sources": [],
    }
    return ds_meta, kn_meta

def k(*a, check=True):
    print("$ kaggle", " ".join(a), flush=True)
    r = subprocess.run(["kaggle", *a], capture_output=True, text=True)
    print(r.stdout[-2000:], r.stderr[-2000:], flush=True)
    if check and r.returncode:
        sys.exit(r.returncode)
    return r

def push(job):
    d = tempfile.mkdtemp()
    skip = lambda ti: None if ("/results" in ti.name or "__pycache__" in ti.name or "/kaggle/out" in ti.name) else ti
    with tarfile.open(os.path.join(d, "bench.tgz.bin"), "w:gz") as t:  # .bin: Kaggle に勝手に展開させない
        t.add(BENCH, arcname="bench", filter=skip)
        ts_path = os.path.join(os.path.dirname(BENCH), "runtime", "tool_selector.py")
        if os.path.exists(ts_path):
            t.add(ts_path, arcname="runtime/tool_selector.py")
        for e in ("h23", "person-yardstick"):  # AppWorld の腕が読む (bench/../experiments/...)
            t.add(os.path.join(BENCH, "..", "experiments", e), arcname="experiments/" + e, filter=skip)
    shutil.copy(job, os.path.join(d, "job.json"))
    ds_meta, kn_meta = build_metadata(USER, DS_SLUG, KN_SLUG)
    json.dump(ds_meta, open(os.path.join(d, "dataset-metadata.json"), "w"))
    exists = k("datasets", "status", DS, check=False).returncode == 0 and "ready" in k("datasets", "status", DS, check=False).stdout
    k("datasets", "version", "-p", d, "-m", "update") if exists else k("datasets", "create", "-p", d)
    for _ in range(60):
        if "ready" in k("datasets", "status", DS, check=False).stdout:
            break
        time.sleep(10)
    kd = tempfile.mkdtemp()
    shutil.copy(os.path.join(HERE, "kernel.py"), kd)
    json.dump(kn_meta, open(os.path.join(kd, "kernel-metadata.json"), "w"))
    k("kernels", "push", "-p", kd, "--accelerator", "NvidiaTeslaT4")

def status():
    return k("kernels", "status", KN, check=False).stdout

def wait():
    while True:
        s = status()
        if any(w in s.lower() for w in ("complete", "error", "cancel")):
            return
        time.sleep(300)

def pull(dst):
    os.makedirs(dst, exist_ok=True)
    k("kernels", "output", KN, "-p", dst, "-o")

if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "push": push(sys.argv[2])
    elif cmd == "status": status()
    elif cmd == "wait": wait()
    elif cmd == "pull": pull(sys.argv[2] if len(sys.argv) > 2 else os.path.join(HERE, "out"))
