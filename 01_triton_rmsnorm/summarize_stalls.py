"""Summarize profile_stalls.sh output: per token count and path, median over repeats of
    sm_active_kcyc   sm__cycles_active.max: cycles the busiest SM had warps resident (excludes host gaps). Cycles, not
                     time: the SM clock inside the kernels is not known in range mode (see sm_ghz)
    sm_ghz, dram_ghz   clocks averaged over the WHOLE range, idle gaps included (0.37-0.79 GHz measured, against
                       1.95 GHz inside kernels in per-kernel mode): not the clock the kernels ran at
    warps       average resident warps per SM sub-partition while active (smsp__warps_active / smsp__cycles ~ occupancy)
    stall_<r>   share of resident-warp cycles stalled for reason r (smsp__warps_issue_stalled_<r> / smsp__warps_active)
B = AB - A is derived for the counters that add up (cycles, stall cycles, instructions, bytes).

    python summarize_stalls.py logs/ncu/stalls_<ts>.csv   -> results/stalls_<gpu>.csv + printed table
"""

import csv
import statistics
import sys
from pathlib import Path

import torch

from profile_stalls import N, REPEATS, TOKENS, WINDOWS

num = lambda s: float(s.replace(",", "")) if s else 0.0  # noqa: E731
MAIN = ["long_scoreboard", "lg_throttle", "barrier", "drain", "membar", "short_scoreboard", "wait", "not_selected",
        "selected", "math_pipe_throttle", "no_instruction", "dispatch_stall", "mio_throttle", "branch_resolving",
        "misc", "imc_miss", "sleeping", "tex_throttle"]


def main(path):
    rows = [r for r in csv.DictReader(open(path)) if r["ID"].isdigit()]
    assert len(rows) == len(TOKENS) * REPEATS * len(WINDOWS), len(rows)
    gpu = torch.cuda.get_device_name()
    out, k = [], 0
    for M in TOKENS:
        got = {w: [] for w in WINDOWS}
        for _ in range(REPEATS):
            for w in WINDOWS:
                got[w].append(rows[k])
                k += 1
        med = {w: {key: statistics.median(num(x[key]) for x in got[w]) for key in got[w][0]
                   if key.startswith(("sm__", "smsp__", "dram__"))}
               for w in WINDOWS}
        med["B=AB-A"] = {key: med["AB"][key] - med["A"][key] for key in med["AB"]}
        for w in ["A", "B=AB-A", "AB", "F"]:
            m = med[w]
            active = m["smsp__warps_active.sum"]
            row = dict(gpu=gpu, N=N, M=M, path=w,
                       sm_active_kcyc=round(m["sm__cycles_active.max"] / 1e3, 1),
                       sm_ghz=round(med["F" if w == "F" else "AB"]["sm__cycles_elapsed.avg.per_second"] / 1e9, 3),
                       dram_ghz=round(med["F" if w == "F" else "AB"]["dram__cycles_elapsed.avg.per_second"] / 1e9, 3),
                       inst_M=round(m["smsp__inst_executed.sum"] / 1e6, 3),
                       warp_cycles_M=round(active / 1e6, 3),
                       dram_rd_mib=round(m["dram__bytes_read.sum"] / 2**20, 2),
                       dram_wr_mib=round(m["dram__bytes_write.sum"] / 2**20, 2))
            for s in MAIN:
                row[f"stall_{s}"] = round(m[f"smsp__warps_issue_stalled_{s}.sum"] / active, 4) if active else 0
            out.append(row)

    dest = Path(__file__).parent / "results" / f"stalls_{gpu.replace(' ', '_')}.csv"
    with open(dest, "w", newline="") as f:
        wr = csv.DictWriter(f, fieldnames=list(out[0]))
        wr.writeheader()
        wr.writerows(out)
    top = ["long_scoreboard", "lg_throttle", "barrier", "drain", "short_scoreboard", "wait", "selected"]
    print(f"{'tokens':>6} {'path':>6} {'SM kcyc':>8} {'SM GHz':>6} {'DRAM':>5} {'warp-cyc M':>10} {'inst M':>7}  "
          + " ".join(f"{s[:9]:>9}" for s in top))
    for r in out:
        print(f"{r['M']:>6} {r['path']:>6} {r['sm_active_kcyc']:8.1f} {r['sm_ghz']:6.3f} {r['dram_ghz']:5.2f} "
              f"{r['warp_cycles_M']:10.2f} {r['inst_M']:7.2f}  " + " ".join(f"{r['stall_' + s]:9.2f}" for s in top))
    print(f"CSV -> {dest}")


if __name__ == "__main__":
    main(sys.argv[1])
