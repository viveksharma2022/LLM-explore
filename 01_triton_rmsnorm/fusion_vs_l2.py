"""When does fusing the residual add into RMSNorm pay off? Sweep the token count M, for three starting states of L2.

Unfused (two kernels, the way eager PyTorch runs a decoder layer):
    kernel A:  r += x                 reads x, r   writes r
    kernel B:  y  = rmsnorm(r) * w    reads r      writes y       <- re-reads r
Fused (one kernel, fused_add_rmsnorm):
    reads x, r   writes r, y                                      <- r stays in registers

Counting DRAM passes predicts fused = 4/5 of the unfused traffic (unfused/fused = 1.25x). But B's re-read of r only
costs DRAM bandwidth if r has been evicted from L2 by then, and the cost of every new L2 line depends on what it evicts.
So the answer depends on what L2 holds BEFORE the op. Each timed run starts from one of these states:

    dirty   L2 full of dirty lines (256 MiB of zeros written). Every new line first writes back a dirty one.
            This is what triton.testing.do_bench does between runs; in a running model, earlier kernels' outputs.
    clean   L2 full of clean lines (256 MiB read). New lines evict for free; writes can stay in L2 past the end.
    x_hot   clean, then x is written just before the op, the way the GEMM before the residual add produces it.

    python fusion_vs_l2.py            -> prints a table, writes results/fusion_vs_l2_<gpu>.csv
    python plot_fusion_vs_l2.py       -> draws the chart from that CSV
    python fusion_runs.py             -> the dirty state at N = 4096 in 5 separate processes (run-to-run spread)

GPU clocks must be locked (gpu_clocks.py): checked before measuring and after every timed batch.
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch

import gpu_clocks
from rmsnorm import fused_add_rmsnorm, rmsnorm, rmsnorm_ref_fp32

EPS = 1e-6
DTYPE = torch.bfloat16
TOL = 1.6e-2
HIDDEN = [896, 4096]  # Qwen2.5-0.5B, LLaMA-class 7-8B
TOKENS = [1, 8, 64, 256, 512, 1024, 1536, 2048, 2560, 3072, 4096, 6144, 8192, 12288, 16384, 32768, 65536]
MAX_TENSOR_BYTES = 300 * 2**20  # keep each [M, N] tensor under 300 MiB (fp32 reference included, fits the VRAM budget)
L2_STATES = ["dirty", "clean", "x_hot"]
REPS = 40


class L2State:
    def __init__(self):
        self.buf = torch.ones(256 * 2**20 // 4, device="cuda")

    def set(self, state, x, x_src):
        if state == "dirty":
            self.buf.zero_()
        else:
            self.buf.sum()
            if state == "x_hot":
                x.copy_(x_src)  # stands in for the GEMM that writes x right before the residual add


def time_us(fn, prepare) -> float:
    """Median CUDA-event time of fn; prepare() sets the L2 state before every run (outside the timed region)."""
    times = []
    for _ in range(REPS):
        prepare()
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) * 1e3)
    return statistics.median(times)


def unfused(x, r, w):
    r.add_(x)  # kernel A (one PyTorch elementwise kernel)
    return rmsnorm(r, w, EPS)  # kernel B (our Triton RMSNorm)


def fused(x, r, w):
    return fused_add_rmsnorm(x, r, w, EPS)


def validate(fn, x, r, w):
    r_in = r.clone()
    y = fn(x, r_in, w)
    z = x.float() + r.float()
    torch.testing.assert_close(y.float(), rmsnorm_ref_fp32(z, w, EPS), atol=TOL, rtol=TOL)
    torch.testing.assert_close(r_in.float(), z, atol=TOL, rtol=TOL)
    del r_in, y, z


def main(states=L2_STATES, hidden=HIDDEN, out=None):
    gpu = torch.cuda.get_device_name()
    l2_mb = torch.cuda.get_device_properties(0).L2_cache_size / 2**20
    l2 = L2State()
    clocks = gpu_clocks.require_locked()
    monitor = gpu_clocks.Monitor(background=False).start()
    print(f"{gpu} | clocks locked {clocks} | bf16 | L2 = {l2_mb:.0f} MiB | times in us (median of {REPS}) | speedup = unfused / fused\n")
    print(f"{'N':>5} {'M':>6} {'r MiB':>8} | " + " | ".join(f"{s:>6}: unfused  fused  spd" for s in states))

    rows = []
    for N in hidden:
        for M in TOKENS:
            if M * N * 4 > MAX_TENSOR_BYTES:  # fp32 copies in the reference are the largest tensors
                continue
            g = torch.Generator(device="cuda").manual_seed(0)
            x = torch.randn(M, N, device="cuda", generator=g).to(DTYPE)
            r = torch.randn(M, N, device="cuda", generator=g).to(DTYPE)
            w = (1 + 0.1 * torch.randn(N, device="cuda", generator=g)).to(DTYPE)

            validate(unfused, x, r, w)
            validate(fused, x, r, w)

            x_src, r_run = x.clone(), r.clone()  # both paths update r in place; values don't affect timing
            r_mib = M * N * x.element_size() / 2**20
            cells = []
            for state in states:
                prep = lambda: l2.set(state, x, x_src)  # noqa: E731
                t_unfused = time_us(lambda: unfused(x, r_run, w), prep)
                monitor.sample()
                t_fused = time_us(lambda: fused(x, r_run, w), prep)
                monitor.sample()
                speedup = t_unfused / t_fused
                cells.append(f"{t_unfused:14.1f} {t_fused:6.1f} {speedup:4.2f}")
                rows.append(dict(gpu=gpu, clocks=clocks, l2_mib=round(l2_mb), N=N, M=M, residual_mib=round(r_mib, 3), l2_state=state,
                                 unfused_us=round(t_unfused, 2), fused_us=round(t_fused, 2),
                                 speedup=round(speedup, 3)))
            print(f"{N:>5} {M:>6} {r_mib:8.2f} | " + " | ".join(cells))
            del x, r, w, x_src, r_run
            torch.cuda.empty_cache()
        print()

    print(f"clocks: {monitor.stop()}")
    path = Path(out) if out else Path(__file__).parent / "results" / f"fusion_vs_l2_{gpu.replace(' ', '_')}.csv"
    path.parent.mkdir(exist_ok=True)
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--states", nargs="+", choices=L2_STATES, default=L2_STATES)
    ap.add_argument("--hidden", nargs="+", type=int, default=HIDDEN)
    ap.add_argument("--out", help="CSV path (default results/fusion_vs_l2_<gpu>.csv)")
    a = ap.parse_args()
    main(a.states, a.hidden, a.out)
