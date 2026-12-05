# LLM-explore

LLM inference kernels, built from first principles on a 60 W laptop GPU (RTX 4060 Laptop, sm_89, 32 MB L2,
256 GB/s). Every kernel is validated against a PyTorch FP32 reference before it is benchmarked. Every result comes with
Nsight Compute evidence for *why* it runs at that speed.

| # | Kernel | Language | Status |
|---|---|---|---|
| 01 | [RMSNorm and fused residual-add + RMSNorm](01_triton_rmsnorm/) | Triton | done: tests, benchmarks, ncu |

## Setup

```bash
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install -r requirements.txt
./scripts/check_env.sh          # GPU, driver, torch/triton versions, smoke tests
```

Nsight Compute counters must be readable by normal users (`NVreg_RestrictProfilingToAdminUsers=0`). See
`01_triton_rmsnorm/profile_ncu.sh`.
