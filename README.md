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

## Benchmark setup: locked GPU clocks

All timings and profiles in this repo are taken with the GPU clocks locked. A GPU, a laptop GPU especially,
changes its clocks with load, temperature and power source. On the RTX 4060 Laptop, the memory clock fell from
8001 to 7001 MHz after about 2 s of load on the balanced power profile or on battery. Comparing two kernels is only
fair if both run at the same clock.

**1. Lock the clocks (needs root; resets at reboot):**

```bash
nvidia-smi -q -d SUPPORTED_CLOCKS | less          # pick a graphics and a memory clock your GPU supports
sudo nvidia-smi -lgc 1890,1890                    # graphics clock (values used here: RTX 4060 Laptop)
sudo nvidia-smi -lmc 8001,8001                    # memory clock (8001 MHz = 16 Gbps GDDR6, 256 GB/s)
```

Pick a graphics clock the GPU can hold under sustained load without throttling. Here that is CUDA's reported
clock rate (1890 MHz), well below the 3105 MHz maximum boost. The memory clock is the rated one, so that bandwidth
numbers compare against the spec.

**2. Laptops:** plug in the charger, and set the power profile to performance (`powerprofilesctl set performance`).
On battery, or on the balanced profile, the driver capped this GPU at ~32 W and dropped the memory clock despite
the lock. Switching between battery and AC also dropped the memory lock once. If that happens, re-run the `-lmc` command.

**3. Tell the scripts your values** if they differ from the ones above:

```bash
export GPU_LOCK_GR_MHZ=1890 GPU_LOCK_MEM_MHZ=8001
```

The measuring scripts check the clocks with NVML (`01_triton_rmsnorm/gpu_clocks.py`): once under load before they
start, and again after every timed batch (every 20 ms in a background thread for the Nsight Compute scripts). A run
fails with a "GPU clocks not locked" or "clocks left …" error if any check finds a different clock or power/thermal
throttling. Don't use the results of a failed run.

**4. Undo when done**, so the GPU can idle down again:

```bash
sudo nvidia-smi -rgc && sudo nvidia-smi -rmc      # unlock clocks (a reboot also does this)
powerprofilesctl set balanced                     # optional: the power profile is kept across reboots
```

| Setting | After a reboot |
|---|---|
| Clock locks (`-lgc`, `-lmc`) | reset: lock again before benchmarking |
| Power profile | kept |
| Nsight Compute counter access (`/etc/modprobe.d/`) | kept |
