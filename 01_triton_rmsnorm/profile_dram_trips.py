"""How many times does each path move r between the GPU and DRAM? DRAM bytes (read + written) of the unfused path
[A B] and the fused kernel [F], from Nsight Compute, in units of r (tokens x 4096 x 2 bytes).

Same protocol as the timing sweep (fusion_vs_l2.py, l2_state = dirty): write 256 MiB of zeros (L2 full of dirty lines),
then run the kernels with nothing touching L2 in between. Each window is one ncu range (app-range replay), so the L2
state between kernel 1 and kernel 2 is kept. No host sync between the zero fill and the window, as in the sweep.

DRAM counters are device-wide: anything else using memory during a window (e.g. display scanout) is counted too, a
1-10 MiB error per window, so each window is repeated REPEATS times and the median is used.

    ./profile_dram_trips.sh   -> results/dram_trips_<gpu>.csv
"""

import torch

import gpu_clocks
from rmsnorm import fused_add_rmsnorm, rmsnorm

N, EPS, REPEATS = 4096, 1e-6, 5
TOKENS = [256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 16384]
WINDOWS = ["AB", "F"]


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
        paths = {"AB": lambda: rmsnorm(r.add_(x), w, EPS), "F": lambda: fused_add_rmsnorm(x, r, w, EPS)}
        for _ in range(REPEATS):
            for name in WINDOWS:
                buf.zero_()  # no sync here: same stream order as the timing sweep (zero fill, then the kernels)
                torch.cuda.profiler.start()
                paths[name]()
                torch.cuda.profiler.stop()
                torch.cuda.synchronize()
    print(f"clocks: {monitor.stop()}")
    print(f"profiled {len(TOKENS) * REPEATS * len(WINDOWS)} ranges")


if __name__ == "__main__":
    main()
