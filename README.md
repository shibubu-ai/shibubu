# shibubu

**Same intelligence. Better execution.**

An open research project that improves AI agent performance by redesigning how models observe, execute, and verify actions at inference time.

**Same model. Same hardware. No weight updates.**

[Key Results](#key-results) · [Why shibubu?](#why-shibubu) · [Execution Design](#execution-design) · [Reproduce](#reproduce) · [Citation](CITATION.cff)

---

## Key Results

> **Evaluation scope**: Controlled comparison on identical models, quantization, hardware (Kaggle 2× Tesla T4), and task IDs (`AppWorld test_normal` 48-task subset).

| Benchmark | Model | Baseline (`plain`) | `shibubu` | Delta | Median Input Tokens |
|---|---|---:|---:|---|---|
| **AppWorld `test_normal` (48-task subset)** | Qwen3.5-9B | 20.8% (10/48) | **75.0% (36/48)** | **+54.2 pp** | **0.91×** (`107,726 → 97,903`) |
| **AppWorld `test_normal` (48-task subset)** | Qwen3.5-27B | 45.8% (22/48) | **91.7% (44/48)** | **+45.9 pp** | **0.99×** (`62,924 → 62,478`) |

`test_normal` and `test_challenge` are never mixed when comparing against external baselines.

![Accuracy Comparison](assets/01_accuracy.svg)
![Efficiency Comparison](assets/02_efficiency.svg)
![Reliability Comparison](assets/03_reliability.svg)
![Trade-offs](assets/04_tradeoffs.svg)

---

## Why shibubu?

Language-model agents perform multi-step reasoning, tool selection, state observation, execution, and verification — yet still interact with tools through interfaces built for conventional deterministic software.

`shibubu` investigates whether redesigning execution semantics and runtime interfaces improves:

- **Accuracy** — completing more multi-step tasks with the same model.
- **Efficiency** — reducing wasted turns and output tokens per task.
- **Reliability** — preventing premature completion declarations and unrecoverable execution errors.

---

## Execution Design

The benchmark suite demonstrates three concrete inference-time execution mechanisms implemented in the public code:

1. **Bounded Observation Paging** — Large API outputs and multi-step histories are paged and structured so models preserve goal state without exhausting context.
2. **Completion & Failure Semantics** — Tracking task completion separately from premature termination declarations, alongside step-level exceptions and recovery budgets.
3. **Guarded Code Execution (`bench/mcp_py.py`)** — Static AST import/call allowlist checks (not a full OS security sandbox), file-level snapshot/rollback for tracked workspace writes, and session read caching layered over Python tool execution.

---

## Quickstart

```bash
# Install locally (standard library only, zero external dependencies)
git clone https://github.com/shibubu-ai/shibubu.git && cd shibubu
pip install -e .

# Try bounded observation paging against any OpenAI-compatible server (llama.cpp, Ollama, vLLM)
python3 bench/quickstart.py \
  --base-url http://127.0.0.1:8080/v1 \
  --model Qwen3.5-27B \
  --task "List all files in the workspace and summarize the entry points."
```

## Reproduce

```bash
# 1. Quick verification (unit tests: AST guard, file rollback, seam checks)
python3 -m unittest discover -s bench/tests

# 2. Run a local MCPMark evaluation (e.g., plain vs guarded CodeAct on 5 standard tasks)
python3 bench/mcpmark_run.py --model Qwen3.5-9B --server filesystem --difficulty standard --tasks 5 --arms plain,plain+mpy

# 3. Inspect or dispatch Kaggle T4x2 AppWorld runs (pinned llama.cpp 808d1fe)
python3 bench/kaggle/run.py status
```

See [docs/REPRODUCIBILITY.md](docs/REPRODUCIBILITY.md) for pinned engine commit (`808d1fe`), hardware specs, and greedy decoding settings (`temperature = 0`).

---

## Research Roadmap

- Extended AppWorld evaluation (27B 48-task subset and `test_challenge`)
- Evaluation across multiple model sizes
- MCPMark evaluation
- BFCL-V4 evaluation
- Accuracy–efficiency trade-off analysis
- Independent reproduction of published results

## License

[MIT](LICENSE) · [Citation](CITATION.cff)
