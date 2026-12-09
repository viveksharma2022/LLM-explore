#!/usr/bin/env bash
# Nsight Compute evidence for the vector-add modes (profile_driver.py: per_chunk, static, dynamic at 16384 x 4096).
# Needs counter access for normal users (NVreg_RestrictProfilingToAdminUsers=0) and locked clocks (root README).
# Output: logs/ncu/vector_add_<ts>.ncu-repz, .csv (raw metrics) and a summary table.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
NCU="$CUDA_HOME/bin/ncu"
OUT="$REPO/logs/ncu"
mkdir -p "$OUT"
REP="$OUT/vector_add_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"
# --clock-control none: keep the locked clocks (ncu would otherwise force base clocks)
# --kernel-name add_kernel: only our kernel (not torch's randn/zeros/memset launches)
"$NCU" --profile-from-start off --kernel-name add_kernel --clock-control none \
  --section LaunchStats --section Occupancy --section SpeedOfLight --section MemoryWorkloadAnalysis \
  --section SchedulerStats --metrics smsp__inst_executed.sum,dram__bytes_read.sum,dram__bytes_write.sum \
  -f -o "$REP" python profile_driver.py
REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python summarize_ncu.py "$REP.csv" | tee "$REP.summary.txt"
echo "Report: $REPFILE"
