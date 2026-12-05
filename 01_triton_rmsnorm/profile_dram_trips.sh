#!/usr/bin/env bash
# DRAM bytes moved by the unfused path [A B] and the fused kernel [F], in trips over r (see profile_dram_trips.py).
# Needs GPU counters for normal users (RmProfilingAdminOnly: 0, see profile_ncu.sh). Takes about a minute.
#
#   ./profile_dram_trips.sh   -> logs/ncu/dram_trips_<ts>.ncu-rep[z] + .csv, results/dram_trips_<gpu>.csv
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
REP="$OUT/dram_trips_$(date +%Y%m%d_%H%M%S)"
cd "$HERE"

# --cache-control none / --replay-mode app-range: keep the L2 state between kernel 1 and kernel 2 (see
# profile_mem_levels.sh). Per-kernel replay does not: kernel 2 then hits L2 for only 1-8% of r instead of 99.6-99.9%.
"$NCU" --cache-control none --replay-mode app-range --clock-control none \
  --metrics dram__bytes_read.sum,dram__bytes_write.sum -f -o "$REP" python profile_dram_trips.py

REPFILE="$(ls "$REP".ncu-rep* | head -1)"
"$NCU" -i "$REPFILE" --csv --page raw --print-units base > "$REP.csv"
python - "$REP.csv" <<'EOF'
import csv, statistics, sys
from pathlib import Path

import torch

from profile_dram_trips import N, REPEATS, TOKENS, WINDOWS

rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["ID"].isdigit()]
num = lambda s: float(s.replace(",", ""))  # noqa: E731
assert len(rows) == len(TOKENS) * REPEATS * len(WINDOWS), len(rows)
gpu = torch.cuda.get_device_name()
out, k = [], 0
for M in TOKENS:
    got = {w: [] for w in WINDOWS}
    for _ in range(REPEATS):
        for w in WINDOWS:
            got[w].append(rows[k]); k += 1
    r_bytes = M * N * 2
    for w in WINDOWS:
        rd = statistics.median(num(x["dram__bytes_read.sum"]) for x in got[w])
        wr = statistics.median(num(x["dram__bytes_write.sum"]) for x in got[w])
        out.append(dict(gpu=gpu, N=N, M=M, residual_mib=r_bytes / 2**20, path=w, dram_rd_mib=round(rd / 2**20, 2),
                        dram_wr_mib=round(wr / 2**20, 2), trips_rd=round(rd / r_bytes, 3),
                        trips_wr=round(wr / r_bytes, 3), trips=round((rd + wr) / r_bytes, 3)))
        print(f"{M:6} {w:2}  read {rd / 2**20:7.1f} MiB  write {wr / 2**20:7.1f} MiB  = {(rd + wr) / r_bytes:4.2f} trips over r")
path = Path("results") / f"dram_trips_{gpu.replace(' ', '_')}.csv"
with open(path, "w", newline="") as f:
    wr_ = csv.DictWriter(f, fieldnames=list(out[0])); wr_.writeheader(); wr_.writerows(out)
print(f"CSV -> {path}")
EOF
