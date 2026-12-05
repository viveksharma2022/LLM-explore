"""Per-kernel Nsight Compute profile of kernel 1 (add), kernel 2 (RMSNorm) and the fused kernel after a 256 MB zero
fill. Used for the clocks each kernel ran at (gpc__ / dram__cycles_elapsed.avg.per_second).

Caveat, measured: per-kernel profiling does NOT keep kernel 2's L2 reuse, even with --cache-control none and
single-pass metric groups. Kernel 2 then reads only 0.6-8% of r from L2, against 99.6-99.9% when both kernels run in
one app-range window (profile_dram_trips.sh). Use this script for per-kernel clocks only, not for kernel 2's traffic.

    ncu --profile-from-start off --cache-control none --clock-control none \\
        --metrics gpu__time_duration.sum,gpc__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second \\
        python profile_dirty_kernels.py
"""

import torch

from rmsnorm import fused_add_rmsnorm, rmsnorm

N, EPS, REPEATS = 4096, 1e-6, 3
TOKENS = [256, 512, 1024, 1536, 2048, 3072, 4096]


def main():
    buf = torch.ones(256 * 2**20 // 4, device="cuda")
    for M in TOKENS:
        x = torch.randn(M, N, device="cuda").bfloat16()
        r = torch.randn(M, N, device="cuda").bfloat16()
        w = torch.ones(N, device="cuda", dtype=torch.bfloat16)
        rmsnorm(r.add_(x), w, EPS), fused_add_rmsnorm(x, r, w, EPS)  # JIT warmup, outside the profiled windows
        torch.cuda.synchronize()
        for _ in range(REPEATS):
            buf.zero_()
            torch.cuda.profiler.start()
            r.add_(x)  # kernel 1
            rmsnorm(r, w, EPS)  # kernel 2
            torch.cuda.profiler.stop()
            buf.zero_()
            torch.cuda.profiler.start()
            fused_add_rmsnorm(x, r, w, EPS)  # fused kernel
            torch.cuda.profiler.stop()
        torch.cuda.synchronize()
    print(f"profiled {3 * REPEATS * len(TOKENS)} kernels")


if __name__ == "__main__":
    main()
