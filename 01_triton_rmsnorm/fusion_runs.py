"""Run-to-run spread of the kernel-fusion speedup: the post's protocol (l2_state = dirty, hidden size 4096) measured in
RUNS separate processes. Within one process the speedup repeats to about +-0.02; between processes the small middle
sizes moved by up to ~0.16 (measured), so the figure shows the median of the runs and their min-max range.

    python fusion_runs.py   -> results/fusion_runs_<gpu>.csv (one row per run and token count)
"""

import csv
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

RUNS, N = 5, 4096


def main():
    gpu = torch.cuda.get_device_name()
    here = Path(__file__).parent
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        for run in range(RUNS):
            out = Path(tmp) / f"run{run}.csv"
            subprocess.run([sys.executable, str(here / "fusion_vs_l2.py"), "--states", "dirty", "--hidden", str(N),
                            "--out", str(out)], check=True)
            for r in csv.DictReader(open(out)):
                rows.append(dict(run=run, **r))
    path = here / "results" / f"fusion_runs_{gpu.replace(' ', '_')}.csv"
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    print(f"CSV -> {path}")


if __name__ == "__main__":
    main()
