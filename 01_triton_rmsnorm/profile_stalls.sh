#!/usr/bin/env bash
# Warp stall reasons, SM busy cycles and clocks of [A], [A B] and [F] in app-range replay (see profile_stalls.py).
# Needs GPU counters for normal users (RmProfilingAdminOnly: 0, see profile_ncu.sh). Takes a few minutes.
#
#   ./profile_stalls.sh   -> logs/ncu/stalls_<ts>.ncu-rep[z] + .csv, results/stalls_<gpu>.csv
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
REP="$OUT/stalls_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"

STALLS=(long_scoreboard lg_throttle barrier drain membar short_scoreboard wait not_selected selected
        math_pipe_throttle no_instruction dispatch_stall mio_throttle branch_resolving misc imc_miss sleeping tex_throttle)
METRICS=(
  sm__cycles_active.max sm__cycles_active.avg sm__cycles_elapsed.avg.per_second dram__cycles_elapsed.avg.per_second
  smsp__warps_active.sum smsp__warps_launched.sum smsp__inst_executed.sum
  dram__bytes_read.sum dram__bytes_write.sum
)
for s in "${STALLS[@]}"; do METRICS+=("smsp__warps_issue_stalled_${s}.sum"); done

"$NCU" --cache-control none --replay-mode app-range --clock-control none \
  --metrics "$(IFS=,; echo "${METRICS[*]}")" -f -o "$REP" python profile_stalls.py

REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python summarize_stalls.py "$REP.csv"
