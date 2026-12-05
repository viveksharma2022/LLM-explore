"""Where do the bytes come from? L1 / L2 / DRAM traffic of the unfused and fused paths, per kernel, vs token count.

Unfused path = two kernels:  A  r += x  (PyTorch add)      B  y = rmsnorm(r) * w   (our Triton kernel)
Fused path   = one kernel:    F  r += x; y = rmsnorm(r) * w (our Triton kernel)

Every profiled window starts from one L2 state, prepared exactly like the timing sweep (fusion_vs_l2.L2State):
    clean   256 MiB read: L2 full of clean lines
    dirty   256 MiB of zeros written (what triton.testing.do_bench does): L2 full of dirty lines
    x_hot   clean, then x written just before (like the GEMM that produces x in a real layer)
Kernel B's read of r is the interesting one: it should hit in L2 while r fits there and go to DRAM once r is evicted.

Not meant to be run on its own; see profile_mem_levels.sh. It needs ncu options that keep the real cache state:
    --cache-control none        ncu must NOT flush caches before what it profiles (its default does), or B never hits L2
    --replay-mode app-range     profile each start()/stop() window as ONE unit and rerun the script for every counter
                                pass. Per-kernel profiling is not enough: even with --cache-control none, ncu stops after
                                every kernel to read counters, and B then found nothing of r in L2 (measured: 1% hits,
                                while plain CUDA-event timing shows B reading r from L2 at ~1 TB/s, see l2_reuse_check.py).

Four windows per token count (each starts from the chosen L2 state):
    A     [A]           add alone
    B     A [B]         A runs just before the window opens, so only B is counted
    AB    [A B]         the whole unfused path; AB - A = B without any profiler boundary between the kernels
    F     [F]           fused kernel
"""

import argparse

import torch

from fusion_vs_l2 import L2_STATES, L2State
import gpu_clocks
from rmsnorm import fused_add_rmsnorm, rmsnorm

N = 4096  # hidden size of 7-8B-class models: residual = M x 8 KiB
TOKENS = [1, 8, 64, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 16384]
EPS = 1e-6


def main(state):
    gpu_clocks.require_locked()
    monitor = gpu_clocks.Monitor().start()
    l2 = L2State()

    shapes = []
    for M in TOKENS:
        g = torch.Generator(device="cuda").manual_seed(0)
        x = torch.randn(M, N, device="cuda", generator=g).to(torch.bfloat16)
        r = torch.randn(M, N, device="cuda", generator=g).to(torch.bfloat16)
        w = (1 + 0.1 * torch.randn(N, device="cuda", generator=g)).to(torch.bfloat16)
        shapes.append((M, x, r, r.clone(), w, x.clone()))

    # Warmup outside the profiled windows: Triton JIT compile and PyTorch kernel selection.
    for _, x, r_u, r_f, w, _ in shapes:
        rmsnorm(r_u.add_(x), w, EPS)
        fused_add_rmsnorm(x, r_f, w, EPS)
    torch.cuda.synchronize()

    def window(prepare, before, inside):
        """L2 state -> unprofiled `before` kernels -> profiled `inside` kernels (one ncu range result)."""
        prepare()  # no host sync: same stream order as the timing sweep
        for k in before:
            k()
        torch.cuda.profiler.start()
        for k in inside:
            k()
        torch.cuda.profiler.stop()
        torch.cuda.synchronize()

    for M, x, r_u, r_f, w, x_src in shapes:
        def A():
            r_u.add_(x)

        def B():
            rmsnorm(r_u, w, EPS)

        def F():
            fused_add_rmsnorm(x, r_f, w, EPS)

        def prepare():
            l2.set(state, x, x_src)

        for before, inside in WINDOWS(A, B, F):
            window(prepare, before, inside)
    print(f"clocks: {monitor.stop()}")
    print(f"L2 state {state}: profiled {len(WINDOW_NAMES) * len(TOKENS)} ranges ({', '.join(WINDOW_NAMES)} per token "
          f"count), N={N}")


WINDOW_NAMES = ["A", "B", "AB", "F"]


def WINDOWS(A, B, F):
    return [([], [A]), ([A], [B]), ([], [A, B]), ([], [F])]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--state", choices=L2_STATES, default="clean")
    main(ap.parse_args().state)
