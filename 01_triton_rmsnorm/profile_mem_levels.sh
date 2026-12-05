#!/usr/bin/env bash
# L1 / L2 / DRAM traffic of the unfused (add + RMSNorm) and fused paths vs token count (see profile_mem_levels.py).
# Needs GPU counters for normal users (RmProfilingAdminOnly: 0, see profile_ncu.sh). Takes a few minutes per state.
#
#   ./profile_mem_levels.sh [clean|dirty|x_hot]      (L2 state each window starts from; default clean)
#
# Output: logs/ncu/mem_levels_<state>_<ts>.ncu-rep[z] + .csv, and results/mem_levels_<state>_<gpu>.csv
# (one row per kernel: A, B, B=AB-A, F).
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
NCU="$CUDA_HOME/bin/ncu"

if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params; then
  echo "!! GPU counters are admin-only. See the one-time fix at the top of profile_ncu.sh."
  exit 1
fi

OUT="$REPO/logs/ncu"
mkdir -p "$OUT"
STATE="${1:-clean}"
REP="$OUT/mem_levels_${STATE}_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"

METRICS=(
  gpu__time_duration.sum
  dram__bytes_read.sum dram__bytes_write.sum
  lts__t_bytes.sum lts__t_sectors_op_read.sum lts__t_sectors_op_write.sum
  lts__t_sectors_srcunit_tex_op_read_lookup_hit.sum lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
  l1tex__t_bytes.sum l1tex__t_sector_hit_rate.pct
)

# --cache-control none        keep the L2 state the previous kernel left behind (ncu's default flushes it)
# --replay-mode app-range     one result per profiler start/stop window (the windows replace --profile-from-start);
#                             the GPU runs the kernels inside a window uninterrupted, and every counter pass reruns
#                             the script. Range durations include host launch gaps: kernel times come from CUDA events.
# --clock-control none        real boost clocks
"$NCU" --cache-control none --replay-mode app-range --clock-control none \
  --metrics "$(IFS=,; echo "${METRICS[*]}")" -f -o "$REP" python profile_mem_levels.py --state "$STATE"

REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python summarize_mem_levels.py "$REP.csv" --state "$STATE"
echo "Report: $REPFILE"
