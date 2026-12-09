"""Summary table of an ncu raw CSV: one column per profiled launch, in launch order.

    python summarize_ncu.py <report.csv> [kernel_name] [mode1,mode2,...]
Defaults are profile_ncu.sh's: add_kernel with modes per_chunk, static, dynamic. Metrics missing from the report
are listed as such; warp stall reasons (WarpStateStats section) are printed when present."""

import csv
import sys

KERNEL = sys.argv[2] if len(sys.argv) > 2 else "add_kernel"
MODES = sys.argv[3].split(",") if len(sys.argv) > 3 else ["per_chunk", "static", "dynamic"]
METRICS = [  # (label, metric name, scale)
    ("kernel time (us)", "gpu__time_duration.sum", 1e-3),
    ("grid size (CTAs)", "launch__grid_size", 1),
    ("waves per SM", "launch__waves_per_multiprocessor", 1),
    ("registers per thread", "launch__registers_per_thread", 1),
    ("CTAs/SM limit: warps (threads)", "launch__occupancy_limit_warps", 1),
    ("CTAs/SM limit: shared memory", "launch__occupancy_limit_shared_mem", 1),
    ("CTAs/SM limit: registers", "launch__occupancy_limit_registers", 1),
    ("theoretical occupancy (%)", "sm__maximum_warps_per_active_cycle_pct", 1),
    ("achieved occupancy (%)", "sm__warps_active.avg.pct_of_peak_sustained_active", 1),
    ("DRAM read (MiB)", "dram__bytes_read.sum", 1 / 2**20),
    ("DRAM write (MiB)", "dram__bytes_write.sum", 1 / 2**20),
    ("DRAM throughput (% of peak)", "gpu__dram_throughput.avg.pct_of_peak_sustained_elapsed", 1),
    ("L2 reads from L1 (MiB)", "lts__t_sectors_srcunit_tex_op_read.sum", 32 / 2**20),
    ("instructions executed (M)", "smsp__inst_executed.sum", 1e-6),
    ("FFMA thread instructions (G)", "smsp__sass_thread_inst_executed_op_ffma_pred_on.sum", 1e-9),
    ("FMA-pipe warp instructions (M)", "sm__inst_executed_pipe_fma.sum", 1e-6),
    ("FMA pipe active (% of peak)", "sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active", 1),
    ("issue slots busy (% of peak)", "smsp__issue_active.avg.pct_of_peak_sustained_active", 1),
    ("SM throughput (% of peak)", "sm__throughput.avg.pct_of_peak_sustained_elapsed", 1),
]
STALL_PREFIX, STALL_SUFFIX = "smsp__average_warps_issue_stalled_", "_per_issue_active.ratio"


def num(s):
    try:
        return float(s.replace(",", ""))
    except (ValueError, AttributeError):
        return None


def base_name(name):  # "(anonymous namespace)::setup_add_kernel(const uint4 *, ...)" -> "setup_add_kernel"
    return name.split("(", 1)[0].split("::")[-1].strip() if not name.startswith("(") else \
        name.split("::", 1)[-1].split("(", 1)[0].strip()


rows = [r for r in csv.DictReader(open(sys.argv[1])) if base_name(r.get("Kernel Name", "")) == KERNEL]
rows = [r for r in rows if num(r.get("gpu__time_duration.sum", "")) is not None]
assert len(rows) == len(MODES), f"expected {len(MODES)} profiled launches of {KERNEL}, got {len(rows)}"
w = max(12, max(len(m) for m in MODES) + 2)
print(f"{'':<32}" + "".join(f"{m:>{w}}" for m in MODES))
for label, name, scale in METRICS:
    vals = [num(r.get(name, "")) for r in rows]
    if all(v is None for v in vals):
        print(f"{label:<32}  (metric {name} not in report)")
        continue
    print(f"{label:<32}" + "".join(f"{v * scale:>{w}.2f}" if v is not None else f"{'n/a':>{w}}" for v in vals))

stalls = [k for k in rows[0] if k.startswith(STALL_PREFIX) and k.endswith(STALL_SUFFIX)
          and "not_issued" not in k and any((num(r[k]) or 0) >= 0.05 for r in rows)]
if stalls:
    print("\nwarp stall reasons (cycles per issued instruction, >= 0.05 in some launch)")
    for k in sorted(stalls, key=lambda k: -max(num(r[k]) or 0 for r in rows)):
        label = k[len(STALL_PREFIX):-len(STALL_SUFFIX)]
        print(f"  {label:<30}" + "".join(f"{(num(r[k]) or 0):>{w}.2f}" for r in rows))
