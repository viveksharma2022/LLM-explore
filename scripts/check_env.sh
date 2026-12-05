#!/usr/bin/env bash
# Environment check: toolchain, torch/Triton/nvcc smoke tests, and an optional vLLM run.
#   ./scripts/check_env.sh            # toolchain + torch/triton/nvcc checks only
#   ./scripts/check_env.sh --vllm     # also run vLLM (downloads ~1 GB model on first run, uses ~6.4 GB VRAM)
# Full output goes to the terminal and to logs/check_env_<timestamp>.log
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"
mkdir -p logs
LOG="logs/check_env_$(date +%Y%m%d_%H%M%S).log"
exec > >(tee -a "$LOG") 2>&1

RUN_VLLM=0
[[ "${1:-}" == "--vllm" ]] && RUN_VLLM=1

section() { echo; echo "==== $* ===="; }

section "Activate venv"
# shellcheck disable=SC1091
source .venv/bin/activate
echo "python: $(which python) ($(python --version))"
echo "CUDA_HOME=${CUDA_HOME:-<unset>}  TORCH_CUDA_ARCH_LIST=${TORCH_CUDA_ARCH_LIST:-<unset>}"
echo "nvcc: $(which nvcc)"
nvcc --version | tail -1

section "GPU state"
nvidia-smi --query-gpu=name,driver_version,memory.used,memory.free,temperature.gpu,power.draw --format=csv
if pgrep -af "vllm|smoke_vllm" | grep -v -e pgrep -e check_env; then
  echo "!! vLLM-related processes are already running (listed above). Stop them first: pkill -f smoke_vllm"
  exit 1
fi

section "Package versions"
python - <<'EOF'
import importlib.metadata as md
for p in ["torch", "triton", "vllm", "transformers", "flashinfer-python", "ninja", "nvidia-cuda-runtime"]:
    try: print(f"{p:22s} {md.version(p)}")
    except md.PackageNotFoundError: print(f"{p:22s} NOT INSTALLED")
EOF

section "Smoke test: cuBLAS / Triton / nvcc extension"
python scripts/smoke_torch.py

if [[ $RUN_VLLM -eq 1 ]]; then
  section "vLLM smoke test (gpu_memory_utilization=0.78)"
  FREE_MIB=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
  NEED_MIB=$(( 8188 * 78 / 100 ))
  echo "free=${FREE_MIB} MiB, vLLM will reserve ~${NEED_MIB} MiB"
  if (( FREE_MIB < NEED_MIB + 200 )); then
    echo "!! Not enough free VRAM. Close the browser or other GPU apps and retry."
    exit 1
  fi
  python scripts/smoke_vllm.py
else
  echo; echo "(vLLM skipped. Rerun with --vllm to include it.)"
fi

section "Done. Log: $LOG"
