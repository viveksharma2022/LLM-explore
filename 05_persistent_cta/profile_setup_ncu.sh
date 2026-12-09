#!/usr/bin/env bash
# Nsight Compute evidence for setup_add (profile_setup_driver.py: normal and persistent at setup_iters 0, 4, 64, 256).
# Needs counter access for normal users (NVreg_RestrictProfilingToAdminUsers=0) and locked clocks (root README);
# pass the locked graphics clock, e.g.  GPU_LOCK_GR_MHZ=1500 ./profile_setup_ncu.sh
# Output: logs/ncu/setup_add_<ts>.ncu-repz, .csv (raw metrics) and a summary table.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
NCU="$CUDA_HOME/bin/ncu"
OUT="$REPO/logs/ncu"
mkdir -p "$OUT"
REP="$OUT/setup_add_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"
METRICS=smsp__inst_executed.sum,smsp__sass_thread_inst_executed_op_ffma_pred_on.sum,sm__inst_executed_pipe_fma.sum
METRICS=$METRICS,sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,smsp__issue_active.avg.pct_of_peak_sustained_active
METRICS=$METRICS,lts__t_sectors_srcunit_tex_op_read.sum,dram__bytes_read.sum,dram__bytes_write.sum
# --clock-control none: keep the locked clocks (ncu would otherwise force base clocks)
"$NCU" --profile-from-start off --kernel-name setup_add_kernel --clock-control none \
  --section LaunchStats --section Occupancy --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section SchedulerStats --section WarpStateStats --metrics "$METRICS" \
  -f -o "$REP" python profile_setup_driver.py
REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python summarize_ncu.py "$REP.csv" setup_add_kernel \
  normal_0,pers_0,normal_4,pers_4,normal_64,pers_64,normal_256,pers_256 | tee "$REP.summary.txt"
echo "Report: $REPFILE"
