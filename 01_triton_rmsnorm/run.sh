#!/usr/bin/env bash
# Correctness first, then inspection, then benchmark. Benchmark runs only if all tests pass.
#   ./01_triton_rmsnorm/run.sh                    # bf16 benchmark
#   ./01_triton_rmsnorm/run.sh --dtype fp16       # any bench_rmsnorm.py flags pass through (--no-compile, --no-vllm)
#   SKIP_BENCH=1 ./01_triton_rmsnorm/run.sh       # tests + inspection only
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
mkdir -p "$REPO/logs"
LOG="$REPO/logs/rmsnorm_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
cd "$HERE"

if ! python -c "import pytest, triton, torch" 2>/dev/null; then
  echo "!! Missing packages in .venv. Install with:  uv pip install -r $REPO/requirements.txt"
  exit 1
fi

echo "==== GPU state ===="
nvidia-smi --query-gpu=name,memory.used,memory.free,temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv

echo; echo "==== 1/3 Accuracy tests vs fp32 reference ===="
python -m pytest test_rmsnorm.py -q -p no:cacheprovider

echo; echo "==== 2/3 Compiled-kernel inspection (regs, spills, load width, layout) ===="
python inspect_kernel.py

if [[ "${SKIP_BENCH:-0}" == "1" ]]; then
  echo; echo "(benchmark skipped)"
else
  echo; echo "==== 3/3 Benchmark (torch.compile first-run compiles take a few minutes) ===="
  python bench_rmsnorm.py "$@"
fi

echo; echo "==== Done. Log: $LOG ===="
