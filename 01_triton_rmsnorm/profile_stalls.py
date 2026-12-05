"""Where does each path spend its time? Warp stall reasons, SM busy cycles and clocks of the unfused path [A B] and the
fused kernel [F], from Nsight Compute in app-range replay (the only ncu mode that keeps kernel 2's L2 reuse).

Same protocol as the timing sweep (fusion_vs_l2.py, l2_state = dirty): write 256 MiB of zeros, then the kernels, with
no host sync in between and nothing touching L2 between kernel 1 and kernel 2. Windows per token count:
    A    [A]      add alone
    AB   [A B]    the whole unfused path (B = AB - A)
    F    [F]      fused kernel

Range durations include host gaps, so time inside the kernels comes from SM-side counters: an SM counts a cycle as
active only while a warp is resident on it, and stall counters only count cycles of resident warps.

    ./profile_stalls.sh   -> results/stalls_<gpu>.csv
"""

import torch

import gpu_clocks
from rmsnorm import fused_add_rmsnorm, rmsnorm

N, EPS, REPEATS = 4096, 1e-6, 3
TOKENS = [256, 512, 1024, 2048, 4096, 16384]
WINDOWS = ["A", "AB", "F"]


def main():
    gpu_clocks.require_locked()
    monitor = gpu_clocks.Monitor().start()
    buf = torch.ones(256 * 2**20 // 4, device="cuda")
    for M in TOKENS:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(M, N, device="cuda", generator=g).to(torch.bfloat16)
        r = torch.randn(M, N, device="cuda", generator=g).to(torch.bfloat16)
        w = (1 + 0.1 * torch.randn(N, device="cuda", generator=g)).to(torch.bfloat16)
        rmsnorm(r.add_(x), w, EPS), fused_add_rmsnorm(x, r, w, EPS)  # JIT warmup outside the windows
        paths = {"A": lambda: r.add_(x), "AB": lambda: rmsnorm(r.add_(x), w, EPS),
                 "F": lambda: fused_add_rmsnorm(x, r, w, EPS)}
        for _ in range(REPEATS):
            for name in WINDOWS:
                buf.zero_()  # no sync: same stream order as the timing sweep
                torch.cuda.profiler.start()
                paths[name]()
                torch.cuda.profiler.stop()
                torch.cuda.synchronize()
    print(f"clocks: {monitor.stop()}")
    print(f"profiled {len(TOKENS) * REPEATS * len(WINDOWS)} ranges")


if __name__ == "__main__":
    main()
