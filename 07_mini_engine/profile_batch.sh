#!/usr/bin/env bash
# Hardware counters for one vLLM decode step with 1 to 256 users (see profile_batch.py). Takes a few minutes.
# Needs GPU counters for normal users (RmProfilingAdminOnly: 0, see 01_triton_rmsnorm/profile_ncu.sh) and locked clocks
# (1500/8001 MHz, see 01_triton_rmsnorm/gpu_clocks.py).
#
#   ./profile_batch.sh
#
# Output: logs/ncu/vllm_batch_<ts>.ncu-rep[z] + .csv + .log, and a table on the screen.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
NCU="$CUDA_HOME/bin/ncu"
export GPU_LOCK_GR_MHZ="${GPU_LOCK_GR_MHZ:-1500}"

if grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params; then
  echo "!! GPU counters are admin-only. See the one-time fix at the top of 01_triton_rmsnorm/profile_ncu.sh."
  exit 1
fi

mkdir -p "$REPO/logs/ncu"
REP="$REPO/logs/ncu/vllm_batch_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"
python -c "from batch_speed import check_clocks; check_clocks()"

METRICS=(
  lts__t_sectors_srcunit_tex_op_read_lookup_miss.sum
  sm__ops_path_tensor_src_bf16_dst_fp32.sum
  sm__cycles_active.avg
  sm__pipe_tensor_op_hmma_cycles_active_v2.avg.pct_of_peak_sustained_active
)
# --replay-mode app-range     one result per profiler start/stop window, works with vLLM's CUDA graphs
# --cache-control none        keep the L2 state of the step before, as in a normal run
# --clock-control none        keep our locked clocks
"$NCU" --replay-mode app-range --cache-control none --clock-control none \
  --metrics "$(IFS=,; echo "${METRICS[*]}")" -f -o "$REP" python profile_batch.py > "$REP.log" 2>&1 \
  || { tail -20 "$REP.log"; exit 1; }
REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python profile_batch.py --report "$REP.csv"
echo "Report: $REPFILE"
