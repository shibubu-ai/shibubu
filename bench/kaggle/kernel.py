# Kaggle (GPU T4 x2) で動く側。データセット (bench.tgz + job.json) を読み、
# llama.cpp 808d1fe を CUDA で建て、job.json の probes (載るか・速さ) と shards (BFCL-V4) を回して
# /kaggle/working/out に置く。手元からは bench/kaggle/run.py で push と回収をする。
import glob, json, os, shutil, subprocess, sys, tarfile, time, urllib.request

OUT = "/kaggle/working/out"
os.makedirs(OUT, exist_ok=True)
LOG = open(os.path.join(OUT, "kernel.log"), "a")

def log(*a):
    s = " ".join(str(x) for x in a)
    print(s, flush=True); LOG.write(s + "\n"); LOG.flush()

def sh(cmd, check=True):
    log("$", cmd)
    return subprocess.run(cmd, shell=True, check=check)

src = glob.glob("/kaggle/input/**/job.json", recursive=True)
assert src, "job.json not found under /kaggle/input"
DATA = os.path.dirname(src[0])
JOB = json.load(open(src[0]))
log("job", json.dumps(JOB))
os.makedirs("/tmp/m", exist_ok=True)
tarfile.open(os.path.join(DATA, "bench.tgz.bin"), "r:gz").extractall("/tmp/m", filter="data")
BENCH = "/tmp/m/bench"

sh("nvidia-smi --query-gpu=name,memory.total --format=csv | tee %s/gpu.txt" % OUT)
SRV = "/tmp/llama.cpp/build/bin/llama-server"
t = time.time()
rc = sh("export PATH=/usr/local/cuda/bin:$PATH CUDACXX=/usr/local/cuda/bin/nvcc; "
   "git clone -q https://github.com/ggml-org/llama.cpp /tmp/llama.cpp && cd /tmp/llama.cpp && git checkout -q 808d1fe && "
   "cmake -B build -DGGML_CUDA=ON -DCMAKE_CUDA_ARCHITECTURES=75 -DGGML_CUDA_NO_VMM=ON -DCMAKE_LIBRARY_PATH=/usr/local/cuda/lib64/stubs -DLLAMA_CURL=OFF -DLLAMA_BUILD_TESTS=OFF "
   "-DLLAMA_BUILD_EXAMPLES=OFF > /tmp/cmake.log 2>&1 && cmake --build build --target llama-server -j$(nproc) > /tmp/build.log 2>&1",
   check=False).returncode
for f in ("/tmp/cmake.log", "/tmp/build.log"):
    if os.path.exists(f):
        shutil.copy(f, OUT)
if rc:
    sh("tail -n 40 /tmp/cmake.log /tmp/build.log", check=False)
    sys.exit("llama.cpp build failed")
log("build_sec", round(time.time() - t))

from huggingface_hub import hf_hub_download  # Kaggle の画像に入っている

MODELS = {
    "4b": ("unsloth/Qwen3.5-4B-GGUF", "Qwen3.5-4B-Q4_K_M.gguf"),
    "9b": ("unsloth/Qwen3.5-9B-GGUF", "Qwen3.5-9B-Q4_K_M.gguf"),
    "27b": ("unsloth/Qwen3.5-27B-GGUF", "Qwen3.5-27B-Q4_K_M.gguf"),
    "35b-a3b": ("unsloth/Qwen3.5-35B-A3B-GGUF", "Qwen3.5-35B-A3B-Q4_K_M.gguf"),
}

def fetch(preset):
    repo, f = MODELS[preset]
    t = time.time()
    p = hf_hub_download(repo_id=repo, filename=f, local_dir="/tmp/models")
    log("download", preset, round(os.path.getsize(p) / 2**30, 2), "GiB", round(time.time() - t), "s")
    return p

def probe(preset, path, ctx):
    """載るか (-ngl 99 で起きるか) と速さ (pp/tg tok/s) を 1 回測る。"""
    r = {"model": preset, "ctx": ctx, "file_gib": round(os.path.getsize(path) / 2**30, 2)}
    logf = open("/tmp/probe_%s.log" % preset, "w")
    p = subprocess.Popen([SRV, "-m", path, "-c", str(ctx), "-ngl", "99", "--parallel", "1", "--jinja",
                          "--reasoning", "off", "--port", "8097", "--no-webui"], stdout=logf, stderr=subprocess.STDOUT)
    t = time.time()
    try:
        while time.time() - t < 900:
            if p.poll() is not None:
                break
            try:
                urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2); break
            except Exception:
                time.sleep(2)
        r["load_sec"] = round(time.time() - t)
        if p.poll() is not None:
            r["loaded"] = False
        else:
            r["loaded"] = True
            prompt = "Explain in detail how a hash map works, with examples. " * 40
            body = json.dumps({"prompt": prompt, "n_predict": 256, "temperature": 0, "seed": 100, "ignore_eos": True}).encode()
            res = json.load(urllib.request.urlopen(urllib.request.Request(
                "http://127.0.0.1:8097/completion", body, {"Content-Type": "application/json"}), timeout=1800))
            tm = res["timings"]
            r.update(prompt_tokens=tm["prompt_n"], pp_tok_s=round(tm["prompt_per_second"], 1),
                     gen_tokens=tm["predicted_n"], tg_tok_s=round(tm["predicted_per_second"], 1))
            r["vram_mib"] = subprocess.run("nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits",
                                           shell=True, capture_output=True, text=True).stdout.split()
    except Exception as e:
        r["error"] = repr(e)[:300]
    finally:
        p.terminate(); p.wait()
        logf.close()
        shutil.copy("/tmp/probe_%s.log" % preset, OUT)
    log("PROBE", json.dumps(r))
    return r

def shard(path, arm, name, cat, ids, ctx):
    run = "/tmp/bfclv4_run"
    env = dict(os.environ, BENCH_LLAMA_SERVER=SRV, BENCH_MODEL=path, BENCH_ENGINE_ARGS="-ngl 99",
               BENCH_THREADS=str(os.cpu_count()), CTX=str(ctx), BFCL_RUN_DIR=run, BFCL_VENV="")
    t = time.time()
    rc = subprocess.run(["bash", os.path.join(BENCH, "bfcl4_run_shard.sh"), arm, name, cat,
                         ids if ids == "-" else os.path.join("/tmp/m", ids)], env=env).returncode
    log("SHARD", arm, name, "rc", rc, "sec", round(time.time() - t))
    s = os.path.join(run, "shard_%s_%s" % (arm, name))
    d = os.path.join(OUT, "bfcl4", name)
    os.makedirs(d, exist_ok=True)
    for sub in ("score", "result"):
        if os.path.isdir(os.path.join(s, sub)):
            shutil.copytree(os.path.join(s, sub), os.path.join(d, sub), dirs_exist_ok=True)
    for f in ("gen.log", "eval.log", "server.log", "proxy.out"):
        if os.path.exists(os.path.join(s, f)):
            shutil.copy(os.path.join(s, f), d)

def run_mcpmark(path, preset, item):
    """MCPMark Filesystem を Kaggle GPU 上で回す (kernel.py のビルド修正を自動共有)。"""
    diff = item.get("difficulty", "standard")
    arms = item.get("arms", "plain,plain+mv0,plain+mv1")
    max_turns = int(item.get("max_turns", 30))
    limit = int(item.get("limit", 5))
    note = item.get("note", "kaggle-%s-%s" % (preset, diff))
    base_dir = "/tmp/mcpmark/tasks/filesystem/%s" % diff
    tasks = item.get("tasks") or [
        os.path.relpath(os.path.dirname(m), base_dir)
        for m in sorted(glob.glob(os.path.join(base_dir, "*", "*", "meta.json")))[:limit]
    ]
    import zipfile
    os.makedirs("/tmp/mcpm_env", exist_ok=True)
    for tk in tasks:
        meta = json.load(open(os.path.join(base_dir, tk, "meta.json")))
        url = meta["meta_data"]["stateUrl"]
        state = url.rsplit("/", 1)[1].replace(".zip", "")
        dst = os.path.join("/tmp/mcpm_env", state)
        if os.path.isdir(dst):
            continue
        zpath = "/tmp/%s.zip" % state
        subprocess.run(["curl", "-fsSL", "-A", "Mozilla/5.0", "-o", zpath, url], check=True)
        with zipfile.ZipFile(zpath) as zf:
            zf.extractall("/tmp/mcpm_env")
        if not os.path.isdir(dst):
            os.makedirs(dst, exist_ok=True)
            with zipfile.ZipFile(zpath) as zf:
                zf.extractall(dst)
        os.remove(zpath)
    out_dir = os.path.join(OUT, "mcpmark")
    os.makedirs(out_dir, exist_ok=True)
    out_jsonl = os.path.join(out_dir, "%s.jsonl" % note)
    env = dict(os.environ, BENCH_LLAMA_SERVER=SRV, BENCH_ENGINE_ARGS="-ngl 99 --cache-ram 1024",
               BENCH_THREADS=str(os.cpu_count()), MCPM_INFER_CORES="0-3", MCPM_TOOL_CORES="0-3",
               MCPM_FS_SERVER="/tmp/fsmcp/node_modules/.bin/mcp-server-filesystem",
               MCPM_TRACE=os.path.join(out_dir, "%s_trace.jsonl" % note))
    t = time.time()
    rc = subprocess.run([
        sys.executable, os.path.join(BENCH, "mcpmark_run.py"),
        "--model", path, "--mcpmark", "/tmp/mcpmark", "--env", "/tmp/mcpm_env",
        "--server", "filesystem", "--difficulty", diff, "--tasks", ",".join(tasks),
        "--arms", arms, "--max-turns", str(max_turns), "--out", out_jsonl, "--note", note,
    ], env=env).returncode
    log("MCPMARK", preset, diff, "rc", rc, "sec", round(time.time() - t))


def run_e14(path, preset, item):
    """E14 道具事前選択器 (hybrid / llm) を Kaggle 9B llama-server 上で評価する。"""
    out_dir = os.path.join(OUT, "e14")
    os.makedirs(out_dir, exist_ok=True)
    logf = open("/tmp/e14_%s.log" % preset, "w")
    p = subprocess.Popen([SRV, "-m", path, "-ngl", "99", "-c", "8192", "--parallel", "1",
                          "--reasoning", "off", "--no-webui", "--port", "8097", "--host", "127.0.0.1"],
                         stdout=logf, stderr=subprocess.STDOUT)
    ready = False
    try:
        for _ in range(120):
            if p.poll() is not None:
                break
            try:
                if json.loads(urllib.request.urlopen("http://127.0.0.1:8097/health", timeout=2).read()).get("status") == "ok":
                    ready = True
                    break
            except Exception:
                time.sleep(2)
        if not ready:
            log("E14", preset, "server_failed", p.poll())
            return
        for m in item.get("modes", ["hybrid", "llm"]):
            out_json = os.path.join(out_dir, "e14_%s_%s.json" % (preset, m))
            rc = subprocess.run([
                sys.executable, os.path.join(BENCH, "e14_eval.py"),
                "--mode", m, "--llm-url", "http://127.0.0.1:8097",
                "--pool", item.get("pool", "both"),
                "--max-ratio", str(item.get("max_ratio", 0.40)),
                "--model", preset, "--out", out_json,
            ]).returncode
            log("E14", preset, m, "rc", rc)
    finally:
        p.terminate(); p.wait()
        logf.close()
        shutil.copy("/tmp/e14_%s.log" % preset, OUT)

if JOB.get("shards"):
    sh("pip install -q bfcl-eval==%s soundfile" % JOB.get("bfcl_version", "2026.3.23"))
if JOB.get("mcpmark"):
    sh("pip install -q jinja2")
    sh("if [ ! -d /tmp/mcpmark ]; then git clone -q --depth 1 https://github.com/eval-sys/mcpmark /tmp/mcpmark; fi")
    sh("mkdir -p /tmp/fsmcp && cd /tmp/fsmcp && [ -x node_modules/.bin/mcp-server-filesystem ] || (npm init -y >/dev/null && npm install --no-audit --no-fund @modelcontextprotocol/server-filesystem@2025.12.18)")

def setup_appworld():
    """AppWorld 0.1.3.post1 を python 3.11 の venv に入れる (古い依存を Kaggle の python に混ぜない)。"""
    if os.path.exists("/tmp/aw/data"):
        return
    sh("pip install -q uv && uv venv -q --seed -p 3.11 /tmp/aw/venv && uv pip install -q -p /tmp/aw/venv/bin/python appworld==0.1.3.post1")
    sh("cd /tmp/aw && venv/bin/appworld install && venv/bin/appworld download data")
    sh("cd /tmp/aw && GIT_LFS_SKIP_SMUDGE=1 git clone -q --depth 1 https://github.com/StonyBrookNLP/appworld appworld-repo")

def run_appworld(path, item):
    """AppWorld の型ごとに 3 件 (_1→_2→_3) を腕ごとに 1 本ずつ。30 分を超える用事が 3 件続いたら止める。"""
    d = os.path.join(OUT, "aw")
    os.makedirs(d, exist_ok=True)
    deadline = T0 + float(item.get("deadline_h", 6.5)) * 3600
    slow = 0
    split = item.get("split", "dev")
    call_timeout_s = int(float(item.get("call_timeout_min", 95)) * 60)
    groups = [(tid, [tid]) for tid in item["ids"]] if item.get("ids") else [(T, ["%s_%d" % (T, i) for i in (1, 2, 3)]) for T in item["types"]]
    for T, ids in groups:
        for arm in item["arms"]:
            left = deadline - time.time()
            if left < 600:
                log("AW_STOP deadline"); return
            exp = "%s_%s_%s" % (item.get("tag", "k"), arm, T)
            out = os.path.join(d, "%s_%s.jsonl" % (arm, split if item.get("ids") else T))
            env = dict(os.environ, APPWORLD_ROOT="/tmp/aw", BENCH_APPWORLD_DIR="/tmp/aw", BENCH_LLAMA_SERVER=SRV,
                       BENCH_APPWORLD_PROMPT="/tmp/aw/appworld-repo/experiments/prompts/react_code_agent/instructions.txt",
                       BENCH_ENGINE_ARGS="-ngl 99 --cache-ram 1024 --parallel 1", BENCH_THREADS=str(os.cpu_count()),
                       BENCH_ENGINE_LOG=os.path.join(d, "%s_%s.server.log" % (arm, T)),
                       U1_IDS=" ".join(ids), U1_STORE="/tmp/aw/u1_%s_%s.json" % (arm, T), U1_EXPERIMENT=exp)
            t = time.time()
            p = subprocess.Popen(["/tmp/aw/venv/bin/python3", os.path.join(BENCH, "aw_arm.py"), "--model", path,
                                  "--variant", arm, "--split", split, "--limit", str(len(ids)), "--ids", *ids,
                                  "--temperature", "0", "--seed", "100", "--experiment", exp, "--out", out,
                                  "--steps-out", out.replace(".jsonl", ".steps.jsonl")], env=env, start_new_session=True)
            try:
                rc = p.wait(timeout=min(call_timeout_s, left))
            except subprocess.TimeoutExpired:
                os.killpg(p.pid, 9); rc = "timeout"
                sh("pkill -9 -f llama-server; pkill -9 -f appworld_run.py", check=False)
            src = "/tmp/aw/experiments/outputs/%s" % exp
            if (split == "dev" or item.get("save_outputs")) and os.path.isdir(src):  # dev (公開の 12 件) または save_outputs 指定時だけ、書いたコードと出力を /kaggle/working に残す
                shutil.copytree(src, os.path.join(d, "outputs", exp), dirs_exist_ok=True)
            recs = {}
            if os.path.exists(out):
                for line in open(out):
                    try:
                        r = json.loads(line); recs[r.get("id")] = r
                    except Exception:
                        pass
            log("AW", arm, T, "rc", rc, "sec", round(time.time() - t),
                json.dumps({i: (recs[i].get("seconds"), recs[i].get("finished")) if i in recs else None for i in ids}))
            for i in ids:  # 記録の無い用事 (打ち切り) も 30 分超えとして数える
                slow = slow + 1 if (i not in recs or (recs[i].get("seconds") or 0) > 1800) else 0
                if slow >= 3:
                    log("AW_STOP 3 tasks over 30 min in a row"); return

T0 = time.time()
if JOB.get("appworld"):
    setup_appworld()
probes = []
for preset in JOB.get("models", []):
    path = fetch(preset)
    for sd in JOB.get("shards", []):
        if sd.get("model", "4b") == preset:
            shard(path, sd["arm"], sd["name"], sd["category"], sd["ids"], sd.get("ctx", 16384))
    for mc in JOB.get("mcpmark", []):
        if mc.get("model", "9b") == preset:
            run_mcpmark(path, preset, mc)
    for e14_item in JOB.get("e14", []):
        if e14_item.get("model", "9b") == preset:
            run_e14(path, preset, e14_item)
    for aw in JOB.get("appworld", []):
        if aw.get("model", "9b") == preset:
            run_appworld(path, aw)
    if preset in JOB.get("probe", []):
        probes.append(probe(preset, path, JOB.get("probe_ctx", 16384)))
        json.dump(probes, open(os.path.join(OUT, "probes.json"), "w"), indent=1)
    os.remove(path)  # 次のモデルの置き場を空ける
log("ALL_DONE")
