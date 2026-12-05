# Reproducibility & Scope

## Environment Specification

- **Inference Engine**: `llama.cpp` pinned at commit `808d1fe` (CUDA 12, `--no-vmm` on Turing T4)
- **Hardware**: Kaggle 2× NVIDIA Tesla T4 (32 GB total VRAM)
- **Models**: Qwen3.5-9B / Qwen3.5-27B (GGUF, zero fine-tuning / zero weight updates)
- **Sampling**: Greedy decoding (`temperature = 0`), identical task instructions and Task IDs across baseline and experimental arms (execution-mode context differs by arm)

## Scope

This repository provides the open benchmark harness (`bench/`), reproducible experiment runners (`experiments/`), unit tests, and evaluation results. Any claim in `README.md` is strictly scoped to the public evaluation splits (`AppWorld test_normal`, `MCPMark Filesystem standard`, etc.) and paired baselines run under identical conditions.
