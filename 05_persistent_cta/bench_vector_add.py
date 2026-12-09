"""Persistent vs per-chunk CTAs on a bf16 vector add (the LLM residual add): three measurements.
Run test_vector_add.py first.

1. speed:     time of c = a + b for [tokens, 4096] bf16, tokens 1 (decode) to 32768 (long prefill), for per-chunk,
              persistent static, persistent dynamic, and torch's own add. L2 is cleaned before each call (256 MiB read).
2. balance:   when does each CTA finish? Persistent static gives every CTA the same number of chunks up front;
              recorded in the kernel with %globaltimer at tokens = 32768.
3. sharing:   while a long add runs on a low-priority stream, a small kernel is launched on a high-priority stream
              (stand-in for other work, e.g. a communication kernel). Measured: its launch-to-finish time, for
              per-chunk, persistent on all SMs, and persistent leaving 2 SMs free.

GPU clocks must be locked (root README); the script checks and refuses otherwise.

    python bench_vector_add.py           -> results/vector_add_{speed,balance,sharing}_<gpu>_<MHz>MHz.csv
    (MHz = the locked graphics clock, gpu_clocks.GR_MHZ; e.g. GPU_LOCK_GR_MHZ=1500 python bench_vector_add.py)
    python bench_vector_add.py --smoke   quick run, no clock check, nothing saved
"""

import argparse
import csv
import statistics
import sys
import time
from pathlib import Path

import torch

from vector_add import SMS, add_dynamic, add_per_chunk, add_static, add_traced, aux, ctas_per_sm, persistent_grid

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "01_triton_rmsnorm"))
import gpu_clocks  # noqa: E402

HIDDEN = 4096
RESULTS = Path(__file__).resolve().parent / "results"
GPU = torch.cuda.get_device_name().replace(" ", "_")


def time_us(fn, flush, reps):
    """Median of `reps` single calls, CUDA events, L2 cleaned before each."""
    out = []
    for _ in range(reps):
        flush()
        s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        s.record()
        fn()
        e.record()
        e.synchronize()
        out.append(s.elapsed_time(e) * 1e3)
    return statistics.median(out)


def speed(tokens_list, reps, monitor):
    buf = torch.empty(256 * 2**20 // 4, device="cuda")
    flush = lambda: buf.sum()  # noqa: E731
    rows = []
    for T in tokens_list:
        a = torch.randn(T, HIDDEN, device="cuda").bfloat16()
        b = torch.randn(T, HIDDEN, device="cuda").bfloat16()
        fns = {"per_chunk": lambda: add_per_chunk(a, b), "static": lambda: add_static(a, b),
               "dynamic": lambda: add_dynamic(a, b), "torch": lambda: a + b}
        for f in fns.values():
            f()
        nbytes = 3 * a.numel() * 2  # read a, read b, write c
        row = {"tokens": T, "MiB_moved": round(nbytes / 2**20, 3), "chunks": -(-a.numel() // 2048)}
        for name, f in fns.items():
            us = time_us(f, flush, reps)
            monitor.sample()
            row[f"{name}_us"], row[f"{name}_GBps"] = round(us, 2), round(nbytes / us / 1e3, 1)
        rows.append(row)
        print(f"tokens {T:>6} ({row['chunks']:>6} chunks): " + "  ".join(
            f"{n} {row[f'{n}_us']:>8.1f} us {row[f'{n}_GBps']:>6.1f} GB/s" for n in fns))
    return rows


def balance(tokens, monitor):
    a = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    b = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    rows = []
    print(f"\nCTA finish times, tokens = {tokens}:")
    for name, grid, dyn in [("per_chunk", 0, False), ("static", persistent_grid(), False),
                            ("dynamic", persistent_grid(), True)]:
        for _ in range(3):  # last of 3 runs
            torch.cuda.synchronize()
            s, e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            s.record()
            _, tr = add_traced(a, b, grid, dyn)
            e.record()
        torch.cuda.synchronize()
        monitor.sample()
        tr = tr.cpu().double()
        fin = (tr[:, 2] - tr[:, 2].min()) / 1e3  # us after the first CTA finished
        row = {"mode": name, "ctas": len(tr), "kernel_us": round(s.elapsed_time(e) * 1e3, 1),
               "chunks_per_cta_min": int(tr[:, 1].min()), "chunks_per_cta_max": int(tr[:, 1].max()),
               "finish_spread_us": round(fin.max().item(), 1),
               "finish_p10_us": round(fin.quantile(0.1).item(), 1), "finish_p90_us": round(fin.quantile(0.9).item(), 1)}
        rows.append(row)
        print(f"  {name:<10} {row['ctas']:>6} CTAs, {row['chunks_per_cta_min']}-{row['chunks_per_cta_max']} chunks each, "
              f"kernel {row['kernel_us']:.0f} us; CTAs finish over {row['finish_spread_us']:.0f} us "
              f"(10% by {row['finish_p10_us']:.0f}, 90% by {row['finish_p90_us']:.0f})")
    return rows


def sharing(tokens, reps, monitor):
    lo, hi = torch.cuda.Stream(priority=0), torch.cuda.Stream(priority=-1)
    a = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    b = torch.randn(tokens, HIDDEN, device="cuda").bfloat16()
    x = torch.zeros(2 * 2**20, device="cuda")  # 8 MiB
    small = lambda: aux(x, 4 * SMS)  # noqa: E731
    per_sm = ctas_per_sm()
    cases = {"per_chunk": lambda: add_per_chunk(a, b),
             f"static, all {SMS} SMs": lambda: add_static(a, b),
             f"static, {SMS - 2} SMs (2 left free)": lambda: add_static(a, b, (SMS - 2) * per_sm)}
    alone = time_us(small, lambda: None, reps)
    print(f"\nsmall kernel alone: {alone:.1f} us")
    rows = []
    for name, big in cases.items():
        lat, big_us, at = [], [], []
        for _ in range(reps):
            torch.cuda.synchronize()
            g0, g1, s0, s1 = (torch.cuda.Event(enable_timing=True) for _ in range(4))
            with torch.cuda.stream(lo):
                g0.record()
                big()
                g1.record()
            time.sleep(0.0005)  # the big add (~3 ms) is running now
            with torch.cuda.stream(hi):
                s0.record()
                small()
                s1.record()
            torch.cuda.synchronize()
            assert g0.elapsed_time(s0) > 0 and s0.elapsed_time(g1) > 0, "small kernel not launched during the big add"
            lat.append(s0.elapsed_time(s1) * 1e3)
            big_us.append(g0.elapsed_time(g1) * 1e3)
            at.append(g0.elapsed_time(s0) * 1e3)
        monitor.sample()
        row = {"big_add": name, "small_alone_us": round(alone, 1), "small_launch_to_finish_us": round(statistics.median(lat), 1),
               "small_min_us": round(min(lat), 1), "small_max_us": round(max(lat), 1),
               "small_launched_at_us": round(statistics.median(at), 1), "big_add_us": round(statistics.median(big_us), 1)}
        rows.append(row)
        print(f"  during {name:<26} small kernel launch->finish {row['small_launch_to_finish_us']:>7.1f} us "
              f"(min {row['small_min_us']}, max {row['small_max_us']}); launched {row['small_launched_at_us']:.0f} us "
              f"into a {row['big_add_us']:.0f} us add")
    return rows


def save(rows, name):
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"vector_add_{name}_{GPU}_{gpu_clocks.GR_MHZ}MHz.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"wrote {path}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--smoke", action="store_true")
    smoke = ap.parse_args().smoke
    monitor = gpu_clocks.Monitor(background=False)
    if smoke:
        monitor.sample = lambda: None
    else:
        print(f"clocks: {gpu_clocks.require_locked()}")
        monitor.start()
    print(f"{SMS} SMs x {ctas_per_sm()} CTAs/SM = persistent grid of {persistent_grid()} CTAs; hidden = {HIDDEN}\n")
    tokens = [1, 8, 64, 256, 1024, 4096, 16384, 32768]
    sp = speed(tokens[::3] if smoke else tokens, 3 if smoke else 50, monitor)
    bal = balance(32768, monitor)
    sh = sharing(32768, 5 if smoke else 30, monitor)
    if not smoke:
        print(f"clocks: {monitor.stop()}")
        save(sp, "speed"), save(bal, "balance"), save(sh, "sharing")


if __name__ == "__main__":
    main()
