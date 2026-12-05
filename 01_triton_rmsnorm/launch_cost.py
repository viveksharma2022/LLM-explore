"""How much of the small-batch (decode) speedup of kernel fusion is per-kernel start-up cost? Timed with CUDA graphs.

At 1-64 tokens each kernel moves only 8-512 KiB, so its time is mostly the GPU's fixed cost of starting a kernel,
spreading it over the SMs and draining it. CUDA graphs remove the CPU launch cost, not this GPU-side cost.

Three timing methods (hidden size 4096, bf16, median of REPS):
    eager      zero fill (256 MiB, as in fusion_vs_l2.py), then launch normally; CUDA events around one call
    graph_x1   zero fill, then replay a CUDA graph holding one call
    graph_x200 one CUDA graph holding 200 calls back to back; time / 200 = steady-state GPU time per call
               (no CPU launches, no timer overhead; data stays in L2 between calls, so use it only for small sizes)

    python launch_cost.py   -> prints a table, writes results/launch_cost_<gpu>.csv
"""

import csv
import statistics
from pathlib import Path

import torch

import gpu_clocks
from rmsnorm import fused_add_rmsnorm, rmsnorm, rmsnorm_ref_fp32

N, EPS, REPS, ITERS = 4096, 1e-6, 40, 200
TOKENS = [1, 8, 64, 256, 1024]
TOL = 1.6e-2


def event_us(fn, before):
    times = []
    for _ in range(REPS):
        before()
        a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        a.record()
        fn()
        b.record()
        torch.cuda.synchronize()
        times.append(a.elapsed_time(b) * 1e3)
    return statistics.median(times)


def capture(fn, iters):
    side = torch.cuda.Stream()
    side.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(side):  # warm up on a side stream, as torch.cuda.graph requires
        for _ in range(3):
            fn()
    torch.cuda.current_stream().wait_stream(side)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        for _ in range(iters):
            fn()
    return g


def main():
    flush = torch.ones(256 * 2**20 // 4, device="cuda")
    zero_fill = lambda: flush.zero_()  # noqa: E731  same L2 starting state as fusion_vs_l2.py (l2_state = dirty)
    gpu = torch.cuda.get_device_name()
    clocks = gpu_clocks.require_locked()
    monitor = gpu_clocks.Monitor(background=False).start()
    rows = []
    print(f"{gpu} | clocks locked {clocks} | hidden {N} | bf16 | us per call (median of {REPS})\n")
    print(f"{'tokens':>6} {'method':>10} | {'add':>6} {'norm':>6} {'2 kernels':>9} {'fused':>6} | {'speedup':>7}")
    for M in TOKENS:
        x = torch.randn(M, N, device="cuda").bfloat16()
        r = torch.randn(M, N, device="cuda").bfloat16()
        w = (1 + 0.1 * torch.randn(N, device="cuda")).bfloat16()

        # Correctness first (both paths, against the fp32 reference).
        ref = rmsnorm_ref_fp32(x.float() + r.float(), w, EPS)
        r1, r2 = r.clone(), r.clone()
        torch.testing.assert_close(rmsnorm(r1.add_(x), w, EPS).float(), ref, atol=TOL, rtol=TOL)
        torch.testing.assert_close(fused_add_rmsnorm(x, r2, w, EPS).float(), ref, atol=TOL, rtol=TOL)

        fns = {"add": lambda: r.add_(x), "norm": lambda: rmsnorm(r, w, EPS),
               "unfused": lambda: rmsnorm(r.add_(x), w, EPS), "fused": lambda: fused_add_rmsnorm(x, r, w, EPS)}
        for method in ["eager", "graph_x1", "graph_x200"]:
            t = {}
            for name, fn in fns.items():
                if method == "eager":
                    t[name] = event_us(fn, zero_fill)
                elif method == "graph_x1":
                    g = capture(fn, 1)
                    t[name] = event_us(g.replay, zero_fill)
                else:
                    g = capture(fn, ITERS)
                    t[name] = event_us(g.replay, lambda: None) / ITERS
                monitor.sample()  # between timed batches, outside the timed region
            sp = t["unfused"] / t["fused"]
            print(f"{M:>6} {method:>10} | {t['add']:6.2f} {t['norm']:6.2f} {t['unfused']:9.2f} {t['fused']:6.2f} | {sp:6.2f}x")
            rows.append(dict(gpu=gpu, clocks=clocks, N=N, M=M, method=method, add_us=round(t["add"], 3), norm_us=round(t["norm"], 3),
                             unfused_us=round(t["unfused"], 3), fused_us=round(t["fused"], 3), speedup=round(sp, 3)))
        print()

    print(f"clocks: {monitor.stop()}")
    path = Path(__file__).parent / "results" / f"launch_cost_{gpu.replace(' ', '_')}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
