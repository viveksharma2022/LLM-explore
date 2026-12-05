"""Turn the ncu range-replay CSV from profile_mem_levels.sh into per-kernel bytes at each memory level.

    python summarize_mem_levels.py logs/ncu/mem_levels_<ts>.csv --state clean
        -> prints a table, writes results/mem_levels_<state>_<gpu>.csv

The report holds one result per profiler window: A, B, AB, F per token count (see profile_mem_levels.py).
Kernel B is reported twice: from its own window ("B") and as AB - A ("B=AB-A", no profiler boundary between A and B).

Range durations include host-side launch gaps, so kernel times come from CUDA events instead (kernel_times(): same
L2 state setup, median of 30). Bandwidth at a level = bytes at that level / kernel time.

Columns (bytes in MiB; "passes" = bytes / size of one [M, N] bf16 tensor):
  L1_MiB    bytes requested from L1 by loads and stores (l1tex__t_bytes)
  L2_MiB    bytes requested from L2, reads + writes (lts__t_bytes)
  rd_pass   bytes the kernel's loads had to fetch from DRAM / tensor size = L2 read misses from the SMs x 32 B.
            Ideal: add 2 (x, r); norm 1 (r), or 0 if r is still in L2; fused 2 (x, r).
            Why not dram__bytes_read: DRAM counters are device-wide. A range window also spans host launch gaps, where
            display scanout and the driver read DRAM too (measured noise: ~1-10 MiB per window). The L2 counters with
            srcunit_tex only count requests from the SMs, so they reproduce run to run.
  L2hit%    share of the SMs' L2 read sectors that hit in L2
  wr_MiB    raw dram__bytes_write during the kernel. L2 is write-back, so these are the dirty lines L2 evicted while
            the kernel ran: its own writes, or older ones (the dirty state's zeros, or the previous kernel's output).
            Device-wide like the read counter, but write noise measured < 1 MiB per window (display scanout only reads).
"""

import argparse
import csv
import statistics
from pathlib import Path

import torch

from fusion_vs_l2 import L2_STATES, L2State
from profile_mem_levels import EPS, N, TOKENS, WINDOW_NAMES
from rmsnorm import fused_add_rmsnorm, rmsnorm

MIB = 2**20
METRIC = {
    "rd": "dram__bytes_read.sum",
    "wr": "dram__bytes_write.sum",
    "l2": "lts__t_bytes.sum",
    "l1": "l1tex__t_bytes.sum",
    "hit": "lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum",
    "miss": "lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum",
}


def num(s):
    return float(str(s).replace(",", ""))


def kernel_times(M, state, l2, reps=30):
    """Median CUDA-event time (us) of A, B (right after A) and F, each path starting from the given L2 state."""
    x = torch.randn(M, N, device="cuda").to(torch.bfloat16)
    x_src = x.clone()
    r = torch.randn(M, N, device="cuda").to(torch.bfloat16)
    w = torch.ones(N, device="cuda", dtype=torch.bfloat16)
    rmsnorm(r, w, EPS), fused_add_rmsnorm(x, r, w, EPS)  # JIT warmup
    t = {"A": [], "B": [], "F": []}
    for _ in range(reps):
        e = [torch.cuda.Event(enable_timing=True) for _ in range(5)]
        l2.set(state, x, x_src)
        e[0].record(); r.add_(x); e[1].record(); rmsnorm(r, w, EPS); e[2].record()  # noqa: E702
        l2.set(state, x, x_src)
        e[3].record(); fused_add_rmsnorm(x, r, w, EPS); e[4].record()  # noqa: E702
        torch.cuda.synchronize()
        t["A"].append(e[0].elapsed_time(e[1])), t["B"].append(e[1].elapsed_time(e[2]))
        t["F"].append(e[3].elapsed_time(e[4]))
    return {k: statistics.median(v) * 1e3 for k, v in t.items()}


def main(path, state):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    h = next(i for i, r in enumerate(rows) if METRIC["rd"] in r)
    header, data = rows[h], rows[h + 2:]
    assert len(data) == len(WINDOW_NAMES) * len(TOKENS), f"got {len(data)} ranges"
    vals = [{k: num(row[header.index(m)]) for k, m in METRIC.items()} for row in data]

    gpu = torch.cuda.get_device_name()
    l2 = L2State()
    out = []
    print(f"{gpu} | bf16 | N={N} | L2 state: {state} | bytes from ncu range replay, times from CUDA events\n")
    print(f"{'kernel':>8} {'M':>6} {'r MiB':>6} {'us':>7} | {'L1_MiB':>7} {'L2_MiB':>7} {'rd_pass':>7} {'L2hit%':>6} "
          f"{'wr_MiB':>7} | {'L1_GB/s':>7} {'L2_GB/s':>7} {'DRAMrd_GB/s':>11}")
    for j, M in enumerate(TOKENS):
        win = dict(zip(WINDOW_NAMES, vals[j * len(WINDOW_NAMES):(j + 1) * len(WINDOW_NAMES)]))
        win["B=AB-A"] = {k: max(win["AB"][k] - win["A"][k], 0.0) for k in METRIC}
        times = kernel_times(M, state, l2)
        tensor = M * N * 2
        for kernel, w_name, t_key in [("add", "A", "A"), ("norm", "B", "B"), ("norm", "B=AB-A", "B"),
                                      ("fused", "F", "F")]:
            v, t_us = win[w_name], times[t_key]
            rec = dict(gpu=gpu, l2_state=state, kernel=kernel, window=w_name, N=N, M=M, residual_mib=round(tensor / MIB, 3),
                       time_us=round(t_us, 2), l1_mib=round(v["l1"] / MIB, 3), l2_mib=round(v["l2"] / MIB, 3),
                       dram_rd_mib=round(32 * v["miss"] / MIB, 3), dram_rd_passes=round(32 * v["miss"] / tensor, 3),
                       l2_read_hit_pct=round(100 * v["hit"] / max(v["hit"] + v["miss"], 1), 1),
                       l1_gbps=round(v["l1"] / t_us / 1e3, 1), l2_gbps=round(v["l2"] / t_us / 1e3, 1),
                       dram_rd_gbps=round(32 * v["miss"] / t_us / 1e3, 1),
                       raw_dram_rd_mib=round(v["rd"] / MIB, 3), raw_dram_wr_mib=round(v["wr"] / MIB, 3))
            out.append(rec)
            print(f"{w_name:>8} {M:>6} {rec['residual_mib']:6.1f} {t_us:7.1f} | {rec['l1_mib']:7.1f} {rec['l2_mib']:7.1f} "
                  f"{rec['dram_rd_passes']:7.2f} {rec['l2_read_hit_pct']:6.1f} {rec['raw_dram_wr_mib']:7.1f} | "
                  f"{rec['l1_gbps']:7.0f} {rec['l2_gbps']:7.0f} {rec['dram_rd_gbps']:11.0f}")
        print()

    dst = Path(__file__).parent / "results" / f"mem_levels_{state}_{gpu.replace(' ', '_')}.csv"
    with open(dst, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(out[0]))
        writer.writeheader()
        writer.writerows(out)
    print(f"CSV -> {dst}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv")
    ap.add_argument("--state", choices=L2_STATES, default="clean")
    a = ap.parse_args()
    main(a.csv, a.state)
