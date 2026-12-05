"""Print the key Nsight Compute metrics for each profiled RMSNorm launch.

Input: CSV from `ncu -i report.ncu-rep --csv --page raw --print-units base` (one row per kernel launch, one column
per metric, second row = units). Launch order matches profile_driver.CONFIGS (+ the vLLM reference launch).

What each column answers:
  time_us      kernel duration
  DRAM_MB      bytes actually moved to/from DRAM (read + write). Compare with `ideal_MB` = the bytes the op must move.
               DRAM_MB ~ ideal_MB means every byte crosses DRAM once (the weight comes from L2).
  DRAM_GB/s    achieved bandwidth = DRAM bytes / time
  DRAM_%pk     DRAM throughput as % of peak (ncu's Speed-of-Light number). This is the roofline position for a memory-bound op.
  ld_inst      global load instructions executed (warp-level). 128-bit vector loads -> few; scalar loads -> 8x more.
  L1_sect_M    total 32-byte sectors the global loads requested from L1 (millions, hits included).
  sect/req     sectors per load request. With 128-bit loads a warp request covers 32 lanes x 16 B = 512 B = 16 sectors.
               In the scalar N=4097 path each thread still owns 8 consecutive elements, so one scalar load instruction
               also spans 16 sectors (lanes are 16 B apart) but uses only 2 B of each lane's 16 B. sect/req stays ~16,
               while ld_inst and L1_sect_M grow ~8x for the same DRAM bytes. That's the LSU/L1 cost of losing vectorization.
  L2_hit%      L2 hit rate. Weight re-reads should hit; streaming x/y should miss.
  occ%         achieved occupancy (active warps / max warps per SM)
  regs         registers per thread
"""

import csv
import sys

from profile_driver import CONFIGS

METRICS = {
    "time_ns": "gpu__time_duration.sum",
    "dram_rd": "dram__bytes_read.sum",
    "dram_wr": "dram__bytes_write.sum",
    "dram_pct": "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed",
    "ld_inst": "smsp__sass_inst_executed_op_global_ld.sum",
    "ld_req": "l1tex__t_requests_pipe_lsu_mem_global_op_ld.sum",
    "ld_sect": "l1tex__t_sectors_pipe_lsu_mem_global_op_ld.sum",
    "l2_hit": "lts__t_sector_hit_rate.pct",
    "occ": "sm__warps_active.avg.pct_of_peak_sustained_active",
    "regs": "launch__registers_per_thread",
    "grid": "launch__grid_size",
    "block": "launch__block_size",
}


def num(s):
    try:
        return float(str(s).replace(",", ""))
    except ValueError:
        return float("nan")


def main(path):
    with open(path, newline="") as f:
        rows = list(csv.reader(f))
    # ncu may print "==PROF==" lines before the CSV; the header row is the first one containing "Kernel Name".
    h = next(i for i, r in enumerate(rows) if "Kernel Name" in r)
    header, data = rows[h], rows[h + 2:]  # rows[h+1] holds the units
    col = {k: header.index(m) if m in header else None for k, m in METRICS.items()}
    missing = [METRICS[k] for k, c in col.items() if c is None]
    if missing:
        print("note: metrics not in report:", ", ".join(missing))
    kname = header.index("Kernel Name")

    labels = [f"{op} {M}x{N}" for op, M, N in CONFIGS] + [f"vllm_cuda rmsnorm {CONFIGS[0][1]}x{CONFIGS[0][2]}"]
    shapes = [(op, M, N) for op, M, N in CONFIGS] + [("rmsnorm", CONFIGS[0][1], CONFIGS[0][2])]

    print(f"{'launch':34} {'kernel':28} {'time_us':>8} {'ideal_MB':>8} {'DRAM_MB':>8} {'DRAM_GB/s':>9} "
          f"{'DRAM_%pk':>8} {'ld_inst':>9} {'L1_sect_M':>9} {'sect/req':>8} {'L2_hit%':>7} {'occ%':>5} {'regs':>4}")
    for i, r in enumerate(data):
        g = {k: (num(r[c]) if c is not None else float("nan")) for k, c in col.items()}
        label = labels[i] if i < len(labels) else f"launch {i}"
        op, M, N = shapes[i] if i < len(shapes) else ("?", 0, 0)
        ideal = ((2 if op == "rmsnorm" else 4) * M * N + N) * 2 / 1e6  # bf16 bytes
        dram_mb = (g["dram_rd"] + g["dram_wr"]) / 1e6
        t_us = g["time_ns"] / 1e3
        gbps = dram_mb * 1e6 / (g["time_ns"] * 1e-9) / 1e9
        spr = g["ld_sect"] / g["ld_req"] if g["ld_req"] else float("nan")
        print(f"{label:34} {r[kname][:28]:28} {t_us:8.1f} {ideal:8.2f} {dram_mb:8.2f} {gbps:9.1f} "
              f"{g['dram_pct']:8.1f} {g['ld_inst']:9.0f} {g['ld_sect'] / 1e6:9.2f} {spr:8.1f} {g['l2_hit']:7.1f} "
              f"{g['occ']:5.1f} {g['regs']:4.0f}")


if __name__ == "__main__":
    main(sys.argv[1])
