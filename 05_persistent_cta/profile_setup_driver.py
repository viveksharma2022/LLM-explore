"""Launches profiled by profile_setup_ncu.sh: setup_add [16384 tokens, 4096] bf16, normal then persistent,
for setup_iters 0, 4, 64, 256 (8 launches), between torch.cuda.profiler.start()/stop() so warmup is not profiled.
Lock a clock the kernel can hold under load (bench_setup_add.py docstring), e.g. GPU_LOCK_GR_MHZ=1500."""

import sys
from pathlib import Path

import torch

from setup_add import setup_add_normal, setup_add_persistent

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
import gpu_clocks  # noqa: E402

ITERS = [0, 4, 64, 256]

gpu_clocks.require_locked()
monitor = gpu_clocks.Monitor().start()
x = torch.randn(16384, 4096, device="cuda").bfloat16()
r = torch.randn_like(x)
gamma = (1 + 0.1 * torch.randn(4096, device="cuda")).bfloat16()
for it in ITERS:  # warmup
    setup_add_normal(x, r, gamma, it), setup_add_persistent(x, r, gamma, it)
torch.cuda.synchronize()
torch.cuda.profiler.start()
for it in ITERS:
    setup_add_normal(x, r, gamma, it)
    setup_add_persistent(x, r, gamma, it)
torch.cuda.profiler.stop()
torch.cuda.synchronize()
print(f"clocks: {monitor.stop()}")
