"""Does the RMSNorm kernel find r in L2 when it runs right after the add kernel? Timing only, no profiler involved.

For each token count M (hidden size 4096), time kernel B (rmsnorm of r) with CUDA events in two situations:
    warm:  flush L2 -> A (r += x) -> B      B runs right after A, as in the real unfused path
    cold:  flush L2 -> B                    r has to come from DRAM
If r is still in L2 after A, warm B is faster than cold B. Once r no longer fits, both take the same time.

    python l2_reuse_check.py
"""

import statistics

import torch

from rmsnorm import rmsnorm

N = 4096
TOKENS = [256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 16384]
EPS = 1e-6
REPS = 30


def main():
    flush_buf = torch.ones(256 * 2**20 // 4, device="cuda")

    def cold_l2():
        flush_buf.sum()  # read 256 MiB: evicts everything (and writes back dirty lines) before the timed kernel

    def ev():
        return torch.cuda.Event(enable_timing=True)

    print(f"{torch.cuda.get_device_name()} | bf16 | N={N} | rmsnorm kernel time in us (median of {REPS})\n")
    print(f"{'M':>6} {'r MiB':>7} | {'B after A':>9} {'B cold':>8} | {'cold/warm':>9} | {'GB/s warm':>9} {'GB/s cold':>9}")
    for M in TOKENS:
        x = torch.randn(M, N, device="cuda").to(torch.bfloat16)
        r = torch.randn(M, N, device="cuda").to(torch.bfloat16)
        w = torch.ones(N, device="cuda", dtype=torch.bfloat16)
        rmsnorm(r, w, EPS)  # JIT warmup
        warm, cold = [], []
        for _ in range(REPS):
            cold_l2()
            e0, e1 = ev(), ev()
            r.add_(x)  # A
            e0.record()
            rmsnorm(r, w, EPS)  # B, right after A
            e1.record()
            torch.cuda.synchronize()
            warm.append(e0.elapsed_time(e1) * 1e3)

            cold_l2()
            e0, e1 = ev(), ev()
            e0.record()
            rmsnorm(r, w, EPS)  # B with nothing useful in L2
            e1.record()
            torch.cuda.synchronize()
            cold.append(e0.elapsed_time(e1) * 1e3)
        tw, tc = statistics.median(warm), statistics.median(cold)
        nbytes = 2 * M * N * 2  # read r, write y
        print(f"{M:>6} {M * N * 2 / 2**20:7.1f} | {tw:9.1f} {tc:8.1f} | {tc / tw:8.2f}x | "
              f"{nbytes / tw / 1e3:9.0f} {nbytes / tc / 1e3:9.0f}")
        del x, r, w


if __name__ == "__main__":
    main()
