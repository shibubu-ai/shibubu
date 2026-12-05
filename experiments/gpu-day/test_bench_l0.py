"""experiments/gpu-day/bench_l0.py の単体・空回し CLI テスト。

実行:
  python3 -m unittest -v experiments/gpu-day/test_bench_l0.py
"""
import json
import os
import subprocess
import sys
import tempfile
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import bench_l0


class TestBenchL0Parsers(unittest.TestCase):
    def test_parse_nvidia_smi_q(self):
        sample = """
==============NVSMI LOG==============
Driver Version                            : 570.124.06
CUDA Version                              : 12.8
Attached GPUs                             : 1
GPU 00000000:01:00.0
    Product Name                          : NVIDIA GeForce RTX 4090
    Addressing Mode                       : HMM
    PCI
        PCIe Generation
            Max                           : 4
            Current                       : 4
        Link Width
            Max                           : 16x
            Current                       : 16x
    FB Memory Usage
        Total                             : 24564 MiB
"""
        d = bench_l0.parse_nvidia_smi_q(sample)
        self.assertEqual(d["gpu_name"], "NVIDIA GeForce RTX 4090")
        self.assertEqual(d["driver_version"], "570.124.06")
        self.assertEqual(d["cuda_version"], "12.8")
        self.assertEqual(d["pcie_gen"], 4)
        self.assertEqual(d["pcie_width"], 16)
        self.assertEqual(d["vram_mib"], 24564)
        self.assertEqual(d["addressing_mode"], "HMM")

    def test_parse_bandwidth_test(self):
        sample = """
[CUDA Bandwidth Test] - Starting...
Running on...
 Device 0: NVIDIA GeForce RTX 4090
 Host to Device Bandwidth, 1 Device(s)
 PINNED Memory Transfers
   Transfer Size (Bytes)        Bandwidth(GB/s)
   33554432                     26.4
 Device to Host Bandwidth, 1 Device(s)
 PINNED Memory Transfers
   Transfer Size (Bytes)        Bandwidth(GB/s)
   33554432                     25.8
 Device to Device Bandwidth, 1 Device(s)
 PINNED Memory Transfers
   Transfer Size (Bytes)        Bandwidth(GB/s)
   33554432                     912.3
Result = PASS
"""
        d = bench_l0.parse_bandwidth_test(sample)
        self.assertAlmostEqual(d["h2d_gbps"], 26.4)
        self.assertAlmostEqual(d["d2h_gbps"], 25.8)
        self.assertAlmostEqual(d["d2d_gbps"], 912.3)

    def test_parse_dd_speed(self):
        self.assertAlmostEqual(bench_l0.parse_dd_speed("536870912 bytes (537 MB, 512 MiB) copied, 0.085 s, 6.3 GB/s"), 6.3)
        self.assertAlmostEqual(bench_l0.parse_dd_speed("536870912 bytes copied, 1.0 s, 512 MB/s"), 0.512)
        self.assertIsNone(bench_l0.parse_dd_speed("no speed here"))

    def test_parse_proc_meminfo_and_thp(self):
        meminfo = "MemTotal:       65536000 kB\nHugePages_Total:     512\nHugePages_Free:      510\nHugepagesize:       2048 kB\n"
        hp = bench_l0.parse_proc_meminfo(meminfo)
        self.assertEqual(hp["hugepages_total"], 512)
        self.assertEqual(hp["hugepages_free"], 510)
        self.assertEqual(hp["hugepagesize_kb"], 2048)

        self.assertEqual(bench_l0.parse_thp_enabled("always [madvise] never\n"), "madvise")
        self.assertEqual(bench_l0.parse_thp_enabled("[always] madvise never"), "always")

    def test_parse_llama_bench_json_and_gate(self):
        rows_pass = [
            {"n_prompt": 64, "n_gen": 0, "avg_ts": 1850.5, "model_type": "qwen35 27B Q4_K - Medium"},
            {"n_prompt": 512, "n_gen": 0, "avg_ts": 2100.0},
            {"n_prompt": 4096, "n_gen": 0, "avg_ts": 1950.0},
            {"n_prompt": 0, "n_gen": 128, "avg_ts": 25.0},
        ]
        res_pass = bench_l0.parse_llama_bench_json(json.dumps(rows_pass))
        self.assertAlmostEqual(res_pass["pp64_tok_s"], 1850.5)
        self.assertAlmostEqual(res_pass["pp512_tok_s"], 2100.0)
        self.assertAlmostEqual(res_pass["pp4096_tok_s"], 1950.0)
        self.assertAlmostEqual(res_pass["tg128_tok_s"], 25.0)
        self.assertTrue(res_pass["gate_pass"])

        rows_fail = [{"n_prompt": 0, "n_gen": 128, "avg_ts": 24.9}]
        res_fail = bench_l0.parse_llama_bench_json(json.dumps(rows_fail))
        self.assertFalse(res_fail["gate_pass"])


class TestBenchL0SchemaAndDryRun(unittest.TestCase):
    def test_dry_run_cli_and_out_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            out_path = os.path.join(tmp, "l0_out.json")
            proc = subprocess.run(
                [sys.executable, os.path.join(HERE, "bench_l0.py"), "--dry-run", "--out", out_path],
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(proc.returncode, 0, msg=proc.stderr)
            data = json.loads(proc.stdout)
            self.assertEqual(data["meta"]["schema_version"], bench_l0.SCHEMA_VERSION)
            self.assertEqual(data["meta"]["mode"], "dry_run")
            self.assertEqual(bench_l0.validate_result_schema(data), [])
            self.assertTrue(os.path.exists(out_path))
            with open(out_path) as f:
                self.assertEqual(json.load(f), data)

    def test_validate_result_schema_catches_missing_and_bad_types(self):
        data = bench_l0.run_l0_bench(bench_l0.argparse.Namespace(
            dry_run=True,
            require_gpu=False,
            out=None,
            work_dir=os.path.expanduser("~/murasaki-gpu"),
            model_27b=None,
            llama_bench=None,
            bandwidth_test=None,
            ssd_file=None,
            ssd_mb=512,
        ))
        self.assertEqual(bench_l0.validate_result_schema(data), [])

        bad = json.loads(json.dumps(data))
        del bad["hugepages_2mb"]
        bad["meta"]["mode"] = "invalid_mode"
        errs = bench_l0.validate_result_schema(bad)
        self.assertGreaterEqual(len(errs), 2)


if __name__ == "__main__":
    unittest.main()
