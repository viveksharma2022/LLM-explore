"""Launches profiled by profile_ncu.sh: one vector add per mode, [16384 tokens, 4096] bf16, between
torch.cuda.profiler.start()/stop() so warmup launches are not profiled. Order: per_chunk, static, dynamic."""

import sys
from pathlib import Path

import torch

from vector_add import add_dynamic, add_per_chunk, add_static

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
import gpu_clocks  # noqa: E402

gpu_clocks.require_locked()
monitor = gpu_clocks.Monitor().start()
a = torch.randn(16384, 4096, device="cuda").bfloat16()
b = torch.randn_like(a)
for f in (add_per_chunk, add_static, add_dynamic):
    f(a, b)  # warmup
torch.cuda.synchronize()
torch.cuda.profiler.start()
for f in (add_per_chunk, add_static, add_dynamic):
    f(a, b)
torch.cuda.profiler.stop()
torch.cuda.synchronize()
print(f"clocks: {monitor.stop()}")
