"""4090 の日の L0 単体計測スクリプト (GPU 不在時は自動で dry-run)。

1 コマンドで VRAM↔RAM↔SSD 転送速度・固定メモリ・2MB ページ・27B 1 枚載せ速度を
統一 JSON スキーマ (murasaki.l0.4090.v1) で出力する。外部依存なし。
"""
import argparse
import datetime
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import time

SCHEMA_VERSION = "murasaki.l0.4090.v1"
GATE_TG128_MIN_TOK_S = 25.0
HERE = os.path.dirname(os.path.abspath(__file__))

REQUIRED_TOP_KEYS = (
    "meta",
    "env_d0",
    "transfer_vram_ram",
    "transfer_ssd_ram",
    "hugepages_2mb",
    "model_27b_single_gpu",
    "planned_commands",
)

REQUIRED_SECTION_KEYS = {
    "meta": (
        "schema_version",
        "mode",
        "timestamp_utc",
        "as_of",
        "host",
        "repo_commit",
        "gpu_detected",
        "dry_run_reason",
    ),
    "env_d0": (
        "gpu_name",
        "driver_version",
        "cuda_version",
        "pcie_gen",
        "pcie_width",
        "vram_mib",
        "addressing_mode",
        "llama_cpp_commit",
        "model_27b_path",
        "model_27b_sha256",
    ),
    "transfer_vram_ram": (
        "pinned_h2d_gbps",
        "pinned_d2h_gbps",
        "pinned_d2d_gbps",
        "pageable_h2d_gbps",
        "pageable_d2h_gbps",
        "bidirectional_gbps",
    ),
    "transfer_ssd_ram": (
        "buffered_read_gbps",
        "buffered_write_gbps",
        "direct_read_gbps",
        "direct_write_gbps",
        "ssd_to_ram_to_vram_est_gbps",
        "block_size_bytes",
        "test_size_mb",
        "o_direct_supported",
    ),
    "hugepages_2mb": (
        "thp_enabled_mode",
        "hugepages_total",
        "hugepages_free",
        "hugepagesize_kb",
        "pinned_4kb_h2d_gbps",
        "pinned_2mb_h2d_gbps",
        "cumemmap_2mb_ms",
        "cumemmap_1gb_ms",
    ),
    "model_27b_single_gpu": (
        "model_name",
        "quant",
        "gguf_sha256",
        "load_ms",
        "pp64_tok_s",
        "pp512_tok_s",
        "pp4096_tok_s",
        "tg128_tok_s",
        "vram_used_mib",
        "gate_tg128_min_tok_s",
        "gate_pass",
    ),
}


def parse_nvidia_smi_q(text):
    """nvidia-smi -q 出力から D0 環境情報を抽出する。"""
    def _m(pattern):
        m = re.search(pattern, text, re.MULTILINE)
        return m.group(1).strip() if m else None

    pcie_gen_s = _m(r"PCIe Generation[\s\S]*?Current\s*:\s*(\d+)")
    pcie_width_s = _m(r"Link Width[\s\S]*?Current\s*:\s*(\d+)x")
    vram_s = _m(r"FB Memory Usage[\s\S]*?Total\s*:\s*(\d+)\s*MiB")
    return {
        "gpu_name": _m(r"^\s*Product Name\s*:\s*(.+)$"),
        "driver_version": _m(r"^\s*Driver Version\s*:\s*(.+)$"),
        "cuda_version": _m(r"^\s*CUDA Version\s*:\s*(.+)$"),
        "pcie_gen": int(pcie_gen_s) if pcie_gen_s else None,
        "pcie_width": int(pcie_width_s) if pcie_width_s else None,
        "vram_mib": int(vram_s) if vram_s else None,
        "addressing_mode": _m(r"^\s*Addressing Mode\s*:\s*(.+)$"),
    }


def parse_bandwidth_test(text):
    """cuda-samples bandwidthTest 出力から H2D / D2H / D2D (GB/s) を抽出する。"""
    out = {"h2d_gbps": None, "d2h_gbps": None, "d2d_gbps": None}
    section = None
    for line in text.splitlines():
        if "Host to Device Bandwidth" in line:
            section = "h2d_gbps"
        elif "Device to Host Bandwidth" in line:
            section = "d2h_gbps"
        elif "Device to Device Bandwidth" in line:
            section = "d2d_gbps"
        elif section:
            m = re.match(r"^\s*\d+\s+([0-9]+(?:\.[0-9]+)?)\s*$", line)
            if m:
                out[section] = float(m.group(1))
                section = None
    return out


def parse_dd_speed(text):
    """dd 出力から転送速度 (GB/s) を抽出する。"""
    m = re.search(r"([0-9]+(?:\.[0-9]+)?)\s*(GB|MB|kB|B)/s", text)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "GB":
        return val
    if unit == "MB":
        return round(val / 1000.0, 6)
    if unit == "kB":
        return round(val / 1_000_000.0, 6)
    return round(val / 1_000_000_000.0, 6)


def parse_proc_meminfo(text):
    """/proc/meminfo から HugePages_Total / HugePages_Free / Hugepagesize (kB) を抽出する。"""
    def _int(key):
        m = re.search(r"^%s:\s*(\d+)" % re.escape(key), text, re.MULTILINE)
        return int(m.group(1)) if m else None

    return {
        "hugepages_total": _int("HugePages_Total"),
        "hugepages_free": _int("HugePages_Free"),
        "hugepagesize_kb": _int("Hugepagesize"),
    }


def parse_thp_enabled(text):
    """/sys/kernel/mm/transparent_hugepage/enabled から有効モード ([always] / [madvise] / [never]) を抽出する。"""
    m = re.search(r"\[([a-zA-Z]+)\]", text or "")
    return m.group(1) if m else None


def parse_llama_bench_json(text):
    """llama-bench -o json 出力をパースし、pp64/pp512/pp4096/tg128 と gate_pass を返す。"""
    rows = json.loads(text) if isinstance(text, str) else text
    res = {
        "pp64_tok_s": None,
        "pp512_tok_s": None,
        "pp4096_tok_s": None,
        "tg128_tok_s": None,
        "gate_pass": None,
    }
    for row in rows:
        np = int(row.get("n_prompt", 0) or 0)
        ng = int(row.get("n_gen", 0) or 0)
        ts = row.get("avg_ts")
        if ts is None:
            continue
        ts = float(ts)
        if np == 64 and ng == 0:
            res["pp64_tok_s"] = ts
        elif np == 512 and ng == 0:
            res["pp512_tok_s"] = ts
        elif np == 4096 and ng == 0:
            res["pp4096_tok_s"] = ts
        elif ng == 128 and np == 0:
            res["tg128_tok_s"] = ts
    if res["tg128_tok_s"] is not None:
        res["gate_pass"] = res["tg128_tok_s"] >= GATE_TG128_MIN_TOK_S
    return res


def validate_result_schema(data):
    """結果 dict が murasaki.l0.4090.v1 スキーマに適合しているか検査し、エラー一覧を返す。"""
    errors = []
    if not isinstance(data, dict):
        return ["top-level result must be a dict"]
    for key in REQUIRED_TOP_KEYS:
        if key not in data:
            errors.append(f"missing top-level key: {key}")
    for sec, keys in REQUIRED_SECTION_KEYS.items():
        if sec not in data:
            continue
        if not isinstance(data[sec], dict):
            errors.append(f"section {sec} must be a dict")
            continue
        for k in keys:
            if k not in data[sec]:
                errors.append(f"missing key {sec}.{k}")
    meta = data.get("meta")
    if isinstance(meta, dict):
        if meta.get("schema_version") != SCHEMA_VERSION:
            errors.append(f"meta.schema_version must be {SCHEMA_VERSION!r}")
        if meta.get("mode") not in ("live", "dry_run"):
            errors.append(f"invalid meta.mode: {meta.get('mode')!r}")
        if not isinstance(meta.get("gpu_detected"), bool):
            errors.append("meta.gpu_detected must be bool")
        if not isinstance(meta.get("host"), dict):
            errors.append("meta.host must be dict")
    if "planned_commands" in data and not isinstance(data["planned_commands"], dict):
        errors.append("planned_commands must be dict")
    return errors


def _host_info():
    ram_bytes = None
    try:
        if hasattr(os, "sysconf") and "SC_PAGE_SIZE" in os.sysconf_names and "SC_PHYS_PAGES" in os.sysconf_names:
            ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
    except Exception:
        pass
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "cpu_count": os.cpu_count(),
        "ram_bytes": ram_bytes,
        "kernel": platform.release(),
    }


def _git_commit():
    try:
        r = subprocess.run(["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, timeout=5)
        return r.stdout.strip() if r.returncode == 0 else None
    except Exception:
        return None


def _detect_gpu():
    nvsmi = shutil.which("nvidia-smi")
    if not nvsmi:
        return False, "no_gpu_detected"
    try:
        r = subprocess.run([nvsmi, "-L"], capture_output=True, text=True, timeout=5)
        if r.returncode == 0 and "GPU " in r.stdout:
            return True, None
        return False, "no_gpu_detected"
    except Exception:
        return False, "no_gpu_detected"


def _sha256_file_if_exists(path):
    if not path or not os.path.isfile(path):
        return None
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while True:
            chunk = f.read(1024 * 1024)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _planned_commands(work_dir, model_27b, llama_bench, bandwidth_test, ssd_file, ssd_mb):
    probe_cu = os.path.join(HERE, "probe_cuda_l0.cu")
    probe_bin = os.path.join(work_dir, "probe_cuda_l0")
    return {
        "env_d0": "nvidia-smi -q",
        "transfer_vram_ram": [
            f"{bandwidth_test} --memory=pinned",
            f"{bandwidth_test} --memory=pageable",
            f"nvcc -O2 {probe_cu} -o {probe_bin} -lcuda && {probe_bin}",
        ],
        "transfer_ssd_ram": [
            f"dd if=/dev/zero of={ssd_file} bs=1M count={ssd_mb} conv=fdatasync",
            f"dd if={ssd_file} of=/dev/null bs=1M iflag=direct",
            f"dd if=/dev/zero of={ssd_file} bs=1M count={ssd_mb} oflag=direct",
        ],
        "hugepages_2mb": [
            "cat /sys/kernel/mm/transparent_hugepage/enabled",
            "grep -E 'HugePages|Hugepagesize' /proc/meminfo",
            f"{probe_bin} --hugepage",
        ],
        "model_27b_single_gpu": f"{llama_bench} -m {model_27b} -ngl 99 -p 64,512,4096 -n 128 -o json",
    }


def _measure_ssd_linux(ssd_file, ssd_mb):
    out = {
        "buffered_read_gbps": None,
        "buffered_write_gbps": None,
        "direct_read_gbps": None,
        "direct_write_gbps": None,
        "o_direct_supported": hasattr(os, "O_DIRECT"),
    }
    os.makedirs(os.path.dirname(os.path.abspath(ssd_file)), exist_ok=True)
    try:
        r_bw = subprocess.run(
            ["dd", "if=/dev/zero", f"of={ssd_file}", "bs=1M", f"count={ssd_mb}", "conv=fdatasync"],
            capture_output=True, text=True, timeout=120,
        )
        out["buffered_write_gbps"] = parse_dd_speed(r_bw.stderr + r_bw.stdout)

        r_br = subprocess.run(
            ["dd", f"if={ssd_file}", "of=/dev/null", "bs=1M"],
            capture_output=True, text=True, timeout=120,
        )
        out["buffered_read_gbps"] = parse_dd_speed(r_br.stderr + r_br.stdout)

        r_dw = subprocess.run(
            ["dd", "if=/dev/zero", f"of={ssd_file}", "bs=1M", f"count={ssd_mb}", "oflag=direct"],
            capture_output=True, text=True, timeout=120,
        )
        if r_dw.returncode == 0:
            out["direct_write_gbps"] = parse_dd_speed(r_dw.stderr + r_dw.stdout)

        r_dr = subprocess.run(
            ["dd", f"if={ssd_file}", "of=/dev/null", "bs=1M", "iflag=direct"],
            capture_output=True, text=True, timeout=120,
        )
        if r_dr.returncode == 0:
            out["direct_read_gbps"] = parse_dd_speed(r_dr.stderr + r_dr.stdout)
    except Exception:
        pass
    finally:
        if os.path.exists(ssd_file):
            try:
                os.remove(ssd_file)
            except OSError:
                pass
    return out


def run_l0_bench(args=None):
    """L0 計測を実行（GPU 不在または --dry-run 時は空回し JSON を生成）する。"""
    work_dir = os.path.expanduser(getattr(args, "work_dir", None) or "~/murasaki-gpu")
    model_27b = getattr(args, "model_27b", None) or os.path.join(work_dir, "models", "Qwen3.6-27B-Q4_K_M.gguf")
    llama_bench = getattr(args, "llama_bench", None) or os.path.join(work_dir, "llama.cpp", "build", "bin", "llama-bench")
    bandwidth_test = getattr(args, "bandwidth_test", None) or os.path.join(work_dir, "cuda-samples", "bandwidthTest")
    ssd_mb = int(getattr(args, "ssd_mb", 512) or 512)
    ssd_file = getattr(args, "ssd_file", None) or os.path.join(work_dir, "l0_ssd_probe.bin")
    force_dry = bool(getattr(args, "dry_run", False))
    require_gpu = bool(getattr(args, "require_gpu", False))

    gpu_detected, reason = _detect_gpu()
    if require_gpu and not gpu_detected:
        raise RuntimeError("GPU required (--require-gpu) but no NVIDIA GPU detected")

    mode = "dry_run" if (force_dry or not gpu_detected) else "live"
    dry_reason = "dry_run_requested" if force_dry else (reason if not gpu_detected else None)

    now = datetime.datetime.now(datetime.timezone.utc)
    result = {
        "meta": {
            "schema_version": SCHEMA_VERSION,
            "mode": mode,
            "timestamp_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
            "as_of": now.strftime("%Y-%m-%d"),
            "host": _host_info(),
            "repo_commit": _git_commit(),
            "gpu_detected": gpu_detected,
            "dry_run_reason": dry_reason,
        },
        "env_d0": {
            "gpu_name": None,
            "driver_version": None,
            "cuda_version": None,
            "pcie_gen": None,
            "pcie_width": None,
            "vram_mib": None,
            "addressing_mode": None,
            "llama_cpp_commit": "808d1fe",
            "model_27b_path": model_27b,
            "model_27b_sha256": None,
        },
        "transfer_vram_ram": {
            "pinned_h2d_gbps": None,
            "pinned_d2h_gbps": None,
            "pinned_d2d_gbps": None,
            "pageable_h2d_gbps": None,
            "pageable_d2h_gbps": None,
            "bidirectional_gbps": None,
        },
        "transfer_ssd_ram": {
            "buffered_read_gbps": None,
            "buffered_write_gbps": None,
            "direct_read_gbps": None,
            "direct_write_gbps": None,
            "ssd_to_ram_to_vram_est_gbps": None,
            "block_size_bytes": 1048576,
            "test_size_mb": ssd_mb,
            "o_direct_supported": hasattr(os, "O_DIRECT"),
        },
        "hugepages_2mb": {
            "thp_enabled_mode": None,
            "hugepages_total": None,
            "hugepages_free": None,
            "hugepagesize_kb": None,
            "pinned_4kb_h2d_gbps": None,
            "pinned_2mb_h2d_gbps": None,
            "cumemmap_2mb_ms": None,
            "cumemmap_1gb_ms": None,
        },
        "model_27b_single_gpu": {
            "model_name": "Qwen3.5-27B",
            "quant": "Q4_K_M",
            "gguf_sha256": None,
            "load_ms": None,
            "pp64_tok_s": None,
            "pp512_tok_s": None,
            "pp4096_tok_s": None,
            "tg128_tok_s": None,
            "vram_used_mib": None,
            "gate_tg128_min_tok_s": GATE_TG128_MIN_TOK_S,
            "gate_pass": None,
        },
        "planned_commands": _planned_commands(work_dir, model_27b, llama_bench, bandwidth_test, ssd_file, ssd_mb),
    }

    if mode == "live":
        r_smi = subprocess.run(["nvidia-smi", "-q"], capture_output=True, text=True, timeout=15)
        if r_smi.returncode == 0:
            result["env_d0"].update(parse_nvidia_smi_q(r_smi.stdout))

        gguf_sha = _sha256_file_if_exists(model_27b)
        result["env_d0"]["model_27b_sha256"] = gguf_sha
        result["model_27b_single_gpu"]["gguf_sha256"] = gguf_sha

        if os.path.isfile(bandwidth_test):
            r_pin = subprocess.run([bandwidth_test, "--memory=pinned"], capture_output=True, text=True, timeout=60)
            if r_pin.returncode == 0:
                pin = parse_bandwidth_test(r_pin.stdout)
                result["transfer_vram_ram"]["pinned_h2d_gbps"] = pin["h2d_gbps"]
                result["transfer_vram_ram"]["pinned_d2h_gbps"] = pin["d2h_gbps"]
                result["transfer_vram_ram"]["pinned_d2d_gbps"] = pin["d2d_gbps"]
            r_pag = subprocess.run([bandwidth_test, "--memory=pageable"], capture_output=True, text=True, timeout=60)
            if r_pag.returncode == 0:
                pag = parse_bandwidth_test(r_pag.stdout)
                result["transfer_vram_ram"]["pageable_h2d_gbps"] = pag["h2d_gbps"]
                result["transfer_vram_ram"]["pageable_d2h_gbps"] = pag["d2h_gbps"]

        # Optional CUDA micro-probe (pinned 4KB vs 2MB, bidirectional, cuMemMap)
        probe_cu = os.path.join(HERE, "probe_cuda_l0.cu")
        probe_bin = os.path.join(work_dir, "probe_cuda_l0")
        if shutil.which("nvcc") and os.path.isfile(probe_cu):
            os.makedirs(work_dir, exist_ok=True)
            comp = subprocess.run(["nvcc", "-O2", probe_cu, "-o", probe_bin, "-lcuda"], capture_output=True, text=True, timeout=60)
            if comp.returncode == 0:
                pr = subprocess.run([probe_bin], capture_output=True, text=True, timeout=60)
                if pr.returncode == 0:
                    try:
                        pdata = json.loads(pr.stdout)
                        for k in ("bidirectional_gbps",):
                            if k in pdata:
                                result["transfer_vram_ram"][k] = pdata[k]
                        for k in ("pinned_4kb_h2d_gbps", "pinned_2mb_h2d_gbps", "cumemmap_2mb_ms", "cumemmap_1gb_ms"):
                            if k in pdata:
                                result["hugepages_2mb"][k] = pdata[k]
                    except ValueError:
                        pass

        if platform.system() == "Linux":
            ssd_res = _measure_ssd_linux(ssd_file, ssd_mb)
            result["transfer_ssd_ram"].update(ssd_res)
            ssd_r = ssd_res.get("direct_read_gbps") or ssd_res.get("buffered_read_gbps")
            h2d = result["transfer_vram_ram"].get("pinned_h2d_gbps")
            if ssd_r and h2d and (ssd_r + h2d) > 0:
                # 直列 2 段 SSD->RAM->VRAM の実効帯域: 1 / (1/ssd + 1/h2d)
                result["transfer_ssd_ram"]["ssd_to_ram_to_vram_est_gbps"] = round(1.0 / (1.0 / ssd_r + 1.0 / h2d), 3)

            if os.path.isfile("/proc/meminfo"):
                with open("/proc/meminfo") as f:
                    result["hugepages_2mb"].update(parse_proc_meminfo(f.read()))
            thp_path = "/sys/kernel/mm/transparent_hugepage/enabled"
            if os.path.isfile(thp_path):
                with open(thp_path) as f:
                    result["hugepages_2mb"]["thp_enabled_mode"] = parse_thp_enabled(f.read())

        if os.path.isfile(llama_bench) and os.path.isfile(model_27b):
            t0 = time.time()
            r_lb = subprocess.run(
                [llama_bench, "-m", model_27b, "-ngl", "99", "-p", "64,512,4096", "-n", "128", "-o", "json"],
                capture_output=True, text=True, timeout=600,
            )
            if r_lb.returncode == 0:
                result["model_27b_single_gpu"]["load_ms"] = round((time.time() - t0) * 1000.0, 1)
                result["model_27b_single_gpu"].update(parse_llama_bench_json(r_lb.stdout))

    return result


def main(argv=None):
    ap = argparse.ArgumentParser(description="4090 GPU-day L0 benchmark")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--require-gpu", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--work-dir", default="~/murasaki-gpu")
    ap.add_argument("--model-27b", default=None)
    ap.add_argument("--llama-bench", default=None)
    ap.add_argument("--bandwidth-test", default=None)
    ap.add_argument("--ssd-file", default=None)
    ap.add_argument("--ssd-mb", type=int, default=512)
    args = ap.parse_args(argv)

    try:
        data = run_l0_bench(args)
    except RuntimeError as e:
        print(json.dumps({"error": str(e)}), file=sys.stderr)
        return 2

    errs = validate_result_schema(data)
    if errs:
        print(json.dumps({"schema_errors": errs}), file=sys.stderr)
        return 1

    text = json.dumps(data, indent=2, ensure_ascii=False)
    if args.out:
        out_dir = os.path.dirname(os.path.abspath(args.out))
        os.makedirs(out_dir, exist_ok=True)
        with open(args.out, "w") as f:
            f.write(text + "\n")
    print(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
