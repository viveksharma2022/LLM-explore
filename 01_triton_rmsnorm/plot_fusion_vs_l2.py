"""Figure: speedup of fused over unfused residual-add + RMSNorm vs residual size, for three starting states of L2.

    python plot_fusion_vs_l2.py [results/fusion_vs_l2_<gpu>.csv] [--hidden 4096]   -> .svg (+ .png if Chrome exists)
"""

import argparse
import csv
from pathlib import Path

from svg_chart import INK, INK_2, SLOT, Panel, legend, mib_ticks, save, text

STATES = {  # csv l2_state -> legend label; order = categorical slot order
    "x_hot": "x just written by the previous kernel (like in a model)",
    "clean": "clean L2",
    "dirty": "L2 full of dirty lines (Triton do_bench)",
}
W, H = 1100, 640


def main(csv_path, hidden):
    rows = [r for r in csv.DictReader(open(csv_path)) if int(r["N"]) == hidden]
    l2 = float(rows[0]["l2_mib"])
    gpu = rows[0]["gpu"].replace("NVIDIA GeForce ", "")
    p = Panel((90, 150, W - 60, H - 90), (0.004, 200), (0.7, 1.7))
    out = [text(90, 40, "Fusing residual-add + RMSNorm: a sure win only at the two ends", 24, weight="600"),
           text(90, 68, f"Speedup of one fused Triton kernel over two kernels (add, then RMSNorm) · hidden size {hidden} · "
                        f"{gpu} · bf16", 14, INK_2)]
    out += legend(90, 100, [(SLOT[i], lab) for i, lab in enumerate(STATES.values())], gap=22)

    zones = [(0.004, 0.6, "decode: kernel launch floor"), (0.6, 22, "in between: depends on what L2 holds"),
             (22, 200, "bigger than L2")]
    for lo, hi, lab in zones:
        out.append(text((p.sx(lo) + p.sx(hi)) / 2, p.t - 10, lab, 13, INK_2, "middle"))
    # Dead band (shaded first, so grid and data draw on top): no state gains more than ~3% here.
    out.append(f'<rect x="{p.sx(10):.1f}" y="{p.t}" width="{p.sx(18) - p.sx(10):.1f}" height="{p.b - p.t}" '
               f'fill="#f1f1f1"/>')
    out += p.grid(mib_ticks(0.004, 200), [0.7 + 0.1 * i for i in range(11)], lambda v: f"{v:.1f}×")
    out.append(text((p.l + p.r) / 2, H - 30, "Size of the residual tensor  (tokens × hidden size × 2 bytes, log scale)",
                    14, INK_2, "middle"))
    out += p.hline(1.0, "1.0× = no gain", label_x=p.sx(0.0045), above=False)
    out += p.hline(1.25, "1.25× = 5 DRAM passes → 4", dash="6 5", label_x=p.sx(0.0045))
    out += p.vline(l2, f"L2 = {l2:.0f} MiB")

    for i, state in enumerate(STATES):
        pts = [(float(r["residual_mib"]), float(r["speedup"]), r) for r in rows if r["l2_state"] == state]
        out += p.series(pts, SLOT[i], lambda x, y, r: f"{state}: {r['M']} tokens, residual {x:.2f} MiB, "
                                                       f"unfused {r['unfused_us']} us, fused {r['fused_us']} us, {y:.2f}x")
    out.append(text(p.sx(9.2), p.sy(0.79), "shaded: 10–18 MiB, just under L2:", 12, INK, "end", "600"))
    out.append(text(p.sx(9.2), p.sy(0.79) + 16, "no gain in any state", 12, INK, "end", "600"))

    save(out, W, H, Path(csv_path).with_suffix(".svg"))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("csv", nargs="?", default=next((Path(__file__).parent / "results").glob("fusion_vs_l2_*.csv")))
    ap.add_argument("--hidden", type=int, default=4096)
    a = ap.parse_args()
    main(a.csv, a.hidden)
