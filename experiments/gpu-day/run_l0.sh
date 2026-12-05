#!/usr/bin/env bash
set -euo pipefail
REPO=$(cd "$(dirname "$0")/../.." && pwd)
exec python3 "$REPO/experiments/gpu-day/bench_l0.py" "$@"
