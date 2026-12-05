"""Figure: L1 / L2 / DRAM-read bandwidth of the add, RMSNorm and fused kernels vs residual size (from ncu, see
profile_mem_levels.sh). Three panels sharing one y axis.

    python plot_mem_levels.py [results/mem_levels_<gpu>.csv]   -> .svg (+ .png if Chrome exists)
"""

import csv
import sys
from pathlib import Path

from svg_chart import INK, INK_2, SLOT, Panel, legend, line, mib_ticks, save, text

KERNELS = [  # (kernel, window in the CSV, panel title)
    ("add", "A", "A: add kernel  (r += x)"),
    ("norm", "B=AB-A", "B: RMSNorm kernel, right after A"),
    ("fused", "F", "F: fused kernel (add + RMSNorm)"),
]
LEVELS = [("l1_gbps", "L1 (bytes requested)"), ("l2_gbps", "L2 (bytes requested)"),
          ("dram_rd_gbps", "DRAM reads (L2 misses)")]
W, H = 1200, 560
DRAM_PEAK = 256  # GB/s: 128-bit bus x 16 Gbps


def main(csv_path):
    rows = list(csv.DictReader(open(csv_path)))
    gpu = rows[0]["gpu"].replace("NVIDIA GeForce ", "")
    out = [text(70, 40, "Where the bytes come from: the RMSNorm kernel reads r from L2 until r outgrows it", 22,
                weight="600"),
           text(70, 66, f"Bandwidth at each memory level, measured with Nsight Compute · hidden size 4096 · {gpu} · bf16 "
                        f"· each path starts with a clean L2", 14, INK_2)]
    out += legend(70, 98, [(SLOT[i], lab) for i, (_, lab) in enumerate(LEVELS)], gap=26)
    lx = 690
    out += [line(lx, 98, lx + 22, 98, INK_2, 1.5, "6 5"), text(lx + 30, 102, "DRAM peak, 256 GB/s", 13)]

    gap, left, right = 34, 80, 20
    pw = (W - left - right - 2 * gap) / 3
    for k, (kernel, window, title) in enumerate(KERNELS):
        x0 = left + k * (pw + gap)
        p = Panel((x0, 150, x0 + pw, H - 80), (0.04, 200), (0, 1800))
        out.append(text(x0, 140, title, 14, INK, weight="600"))
        out += p.grid(mib_ticks(0.04, 200), range(0, 1801, 300), lambda v: f"{v / 1000:.1f} TB/s" if v else "0",
                      y_labels=(k == 0))
        out += p.hline(DRAM_PEAK, dash="6 5")  # labelled in the legend: every panel has data near 256 GB/s
        out += p.vline(32, "L2 = 32 MiB")
        data = [r for r in rows if r["window"] == window and int(r["M"]) >= 8]
        for i, (col, lab) in enumerate(LEVELS):
            pts = [(float(r["residual_mib"]), float(r[col]), r) for r in data]
            out += p.series(pts, SLOT[i], lambda x, y, r, lab=lab: f"{title} · {lab} · {r['M']} tokens, residual "
                                                                   f"{x:.2f} MiB: {y:.0f} GB/s "
                                                                   f"(L2 read hit {r['l2_read_hit_pct']}%)")
        if kernel == "norm":
            out.append(text(p.sx(1.0), p.sy(1600), "r served by L2,", 12, INK, "middle", "600"))
            out.append(text(p.sx(1.0), p.sy(1600) + 15, "almost no DRAM reads", 12, INK, "middle", "600"))
    out.append(text(W / 2, H - 28, "Size of the residual tensor r  (tokens × 4096 × 2 bytes, log scale)", 14, INK_2,
                    "middle"))
    save(out, W, H, Path(csv_path).with_suffix(".svg"))


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else next((Path(__file__).parent / "results").glob("mem_levels_clean_*.csv")))
