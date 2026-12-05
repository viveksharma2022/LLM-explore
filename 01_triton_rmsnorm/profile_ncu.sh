#!/usr/bin/env bash
# Nsight Compute profile of the RMSNorm kernels (one launch per configuration, see profile_driver.py).
#
# GPU performance counters are admin-only on this driver (RmProfilingAdminOnly: 1), so either:
#   sudo ./01_triton_rmsnorm/profile_ncu.sh                 # run once as root
# or allow normal users permanently (one-time, needs a reboot):
#   echo 'options nvidia NVreg_RestrictProfilingToAdminUsers=0' | sudo tee /etc/modprobe.d/nvidia-profiling.conf
#   sudo update-initramfs -u && sudo reboot
#
# Output: logs/ncu/rmsnorm_<ts>.ncu-rep[z] (newer ncu writes compressed .ncu-repz; open in ncu-ui for the full analysis), .csv (raw metrics), and a summary table.
set -euo pipefail

HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO="$(dirname "$HERE")"
# shellcheck disable=SC1091
source "$REPO/.venv/bin/activate"
NCU="$CUDA_HOME/bin/ncu"

if [[ $(id -u) -ne 0 ]] && grep -q "RmProfilingAdminOnly: 1" /proc/driver/nvidia/params; then
  echo "!! GPU counters are admin-only. Run with sudo, or see the one-time fix at the top of this script."
  exit 1
fi

OWNER="${SUDO_USER:-$(id -un)}"
if [[ $(id -u) -eq 0 ]]; then
  # Keep root-owned JIT artifacts out of the user's ~/.triton cache.
  TRITON_CACHE_DIR="$(mktemp -d)"
  export TRITON_CACHE_DIR
  trap 'rm -rf "$TRITON_CACHE_DIR"' EXIT
fi

OUT="$REPO/logs/ncu"
mkdir -p "$OUT"
REP="$OUT/rmsnorm_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"

echo "==== ncu $("$NCU" --version | tail -1) ===="
# --profile-from-start off : only profile between torch.cuda.profiler.start()/stop() (skips JIT warmup launches)
# --kernel-name regex:rms  : our Triton kernels and vLLM's rms_norm_kernel; nothing else
# --set full               : every section (SOL, memory workload, occupancy, source counters); slow but only ~7 kernels
"$NCU" --profile-from-start off --kernel-name regex:rms --set full --nvtx -f -o "$REP" python profile_driver.py

# ncu 2026.x writes .ncu-repz (compressed); older versions write .ncu-rep
REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
echo; echo "==== Summary (bf16) ===="
python summarize_ncu.py "$REP.csv" | tee "$REP.summary.txt"

[[ $(id -u) -eq 0 ]] && chown -R "$OWNER": "$OUT"
echo; echo "Report: $REPFILE   (GUI: ncu-ui $REPFILE)"
