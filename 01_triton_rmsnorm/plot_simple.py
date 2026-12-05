"""One simple figure for the post: where the add + RMSNorm pair sits in an LLM layer, how much DRAM traffic each path
causes, and how much faster kernel fusion makes it, split into three named regions. x axis = tokens (hidden size 4096).

Measurement protocol (one only): before each run, 256 MB of zeros are written, which fills the L2 cache with dirty
lines (what triton.testing.do_bench does). Then the unfused path runs kernel 1 and kernel 2 back to back with nothing
touching L2 in between; the fused path runs its one kernel. GPU clocks locked (gpu_clocks.py). Data:
results/fusion_runs_*.csv (fusion_runs.py: 5 separate runs) and results/dram_trips_*.csv (ncu, profile_dram_trips.sh).

    python plot_simple.py   -> results/fusion_simple_<gpu>.svg/.png
"""

import csv
import statistics
from pathlib import Path

from svg_chart import INK, INK_2, SLOT, Panel, line, save, text, vtext

RES = Path(__file__).parent / "results"
N = 4096
W, H = 1100, 1240
X_RANGE = (0.7, 50000)
LAUNCH_END, CACHE_FULL = 120, 2560  # region borders in tokens (r = 20 MiB at 2560 tokens: no longer fits with x, y)
TICKS = [(1, "1", "8 KB"), (10, "10", "80 KB"), (100, "100", "800 KB"), (1000, "1,000", "8 MB"),
         (10000, "10,000", "80 MB")]
SHADE = "#f3f3f3"


def load(pattern, **match):
    rows = list(csv.DictReader(open(next(RES.glob(pattern)))))
    return [r for r in rows if all(r[k] == v for k, v in match.items())]


def regions(p, out):
    """Shade regions 1 and 3, so both panels show the same three regions."""
    for lo, hi in [(X_RANGE[0], LAUNCH_END), (CACHE_FULL, X_RANGE[1])]:
        out.append(f'<rect x="{p.sx(lo):.1f}" y="{p.t}" width="{p.sx(hi) - p.sx(lo):.1f}" height="{p.b - p.t}" '
                   f'fill="{SHADE}"/>')


def borders(p, out):
    for v in (LAUNCH_END, CACHE_FULL):
        out.append(line(p.sx(v), p.t, p.sx(v), p.b, INK_2, 1.2, "4 4"))


def x_axis(p, out):
    for v, tok, size in TICKS:
        out.append(text(p.sx(v), p.b + 24, tok, 15, INK, "middle"))
        out.append(text(p.sx(v), p.b + 44, size, 13, INK_2, "middle"))
    out.append(text(p.l - 30, p.b + 24, "tokens", 13, INK_2, "end"))
    out.append(text(p.l - 30, p.b + 44, "size of r", 13, INK_2, "end"))


def main():
    runs = load("fusion_runs_*.csv", N=str(N), l2_state="dirty")
    by_m = {}
    for r in runs:
        by_m.setdefault(int(r["M"]), []).append(float(r["speedup"]))
    speed = [dict(M=m, speedup=statistics.median(v), lo=min(v), hi=max(v), n=len(v), gpu=runs[0]["gpu"],
                  clocks=runs[0]["clocks"]) for m, v in sorted(by_m.items())]
    trips = load("dram_trips_*.csv", N=str(N))
    gpu = speed[0]["gpu"].replace("NVIDIA GeForce ", "")
    blue, orange = SLOT[0], SLOT[1]

    out = [text(60, 46, "Kernel fusion in an LLM layer pays off only when the data is bigger than the GPU's L2 cache", 22,
                weight="600"),
           text(60, 74, f"Residual add + RMSNorm · {gpu} (32 MB L2 cache) · Triton · bf16 · hidden size 4096", 15,
                INK_2)]

    # --- 0: where the pair sits: the residual stream of a pre-norm decoder layer (Llama style) ----------------------
    out.append(text(60, 120, "0. Where it happens: every residual connection of an LLM layer is followed by an RMSNorm",
                    17, weight="600"))
    ys, by, bh, bw = 268, 152, 40, 118  # stream y, box top, box height, box width
    pale, gray = "#e8f1fc", "#cfcfcf"

    def arrow(x1, y1, x2, y2, color=INK_2, width=1.6):
        out.append(line(x1, y1, x2, y2, color, width))
        if x1 == x2:  # vertical: head points along y
            d = 1 if y2 > y1 else -1
            pts = f"{x2},{y2} {x2 - 5},{y2 - 9 * d} {x2 + 5},{y2 - 9 * d}"
        else:
            pts = f"{x2},{y2} {x2 - 9},{y2 - 5} {x2 - 9},{y2 + 5}"
        out.append(f'<polygon points="{pts}" fill="{color}"/>')

    def box(x, label, pair):
        out.append(f'<rect x="{x}" y="{by}" width="{bw}" height="{bh}" rx="6" fill="{pale if pair else "#f3f3f3"}" '
                   f'stroke="{blue if pair else gray}" stroke-width="1.5"/>')
        out.append(text(x + bw / 2, by + 26, label, 15, INK, "middle", "600" if pair else "normal"))

    def plus(x, pair):
        out.append(f'<circle cx="{x}" cy="{ys}" r="13" fill="{pale if pair else SURFACE}" '
                   f'stroke="{blue if pair else INK_2}" stroke-width="1.6"/>')
        out.append(text(x, ys + 6, "+", 20, INK, "middle", "600"))

    # the stream itself
    out.append(text(60, ys + 5, "r", 17, INK, weight="600"))
    arrow(76, ys, 1040, ys, INK, 2.2)
    out.append(text(1046, ys + 5, "", 14))
    # each sub-block: branch off the stream -> RMSNorm -> block -> back onto the stream at (+)
    blocks = [(100, "Attention", False, 470), (510, "MLP", True, 880)]  # (branch x, block, norm paired?, add x)
    for bx, name, norm_pair, ax in blocks:
        nx, kx = bx + 20, bx + 20 + bw + 34
        out.append(line(bx, ys, bx, by + bh / 2, INK_2, 1.6))
        arrow(bx, by + bh / 2, nx, by + bh / 2)
        box(nx, "RMSNorm", norm_pair)
        arrow(nx + bw, by + bh / 2, kx, by + bh / 2)
        box(kx, name, False)
        out.append(line(kx + bw, by + bh / 2, ax, by + bh / 2, INK_2, 1.6))
        arrow(ax, by + bh / 2, ax, ys - 14)
        out.append(text(ax + 6, by + bh / 2 + 34, "x", 14, INK_2, weight="600"))
        plus(ax, True)
    # the norm that follows the MLP's (+): first step of the next layer
    nx = 920
    out.append(line(nx - 20, ys, nx - 20, by + bh / 2, INK_2, 1.6))
    arrow(nx - 20, by + bh / 2, nx, by + bh / 2)
    box(nx, "RMSNorm", True)
    out.append(text(nx + bw / 2, by - 8, "next layer", 13, INK_2, "middle"))
    # dashed outline around each (+) and the RMSNorm right after it = one pair
    for ax, nx_ in [(470, 530), (880, 920)]:
        x0, x1 = ax - 22, nx_ + bw + 8
        out.append(f'<rect x="{x0}" y="{by - 8 if nx_ == 530 else by - 26}" width="{x1 - x0}" '
                   f'height="{ys + 22 - (by - 8 if nx_ == 530 else by - 26)}" rx="9" fill="none" stroke="{blue}" '
                   f'stroke-width="1.5" stroke-dasharray="5 4"/>')
    out.append(text(60, ys + 46, "r = the residual stream: 4096 numbers (8 KB) per token. Each dashed pair = residual add "
                    "(r = r + x) and the RMSNorm that reads the new r:", 14, INK_2))
    out.append(text(60, ys + 66, "2 kernels, or 1 fused kernel. 2 pairs per layer × 32 layers = 64 pairs in every forward "
                    "pass of an 8B model (Llama-3-8B shape).", 14, INK_2))

    # --- 1: DRAM traffic of each path, in trips of r ---------------------------------------------------------------
    top = Panel((140, 420, W - 50, 620), X_RANGE, (0, 4))
    out.append(text(60, 380, "1. DRAM reads, measured with Nsight Compute: how many times each path reads r-sized data "
                    "from DRAM", 17, weight="600"))
    out.append(text(60, 400, "(bytes read from DRAM ÷ size of r; median of 5 runs)", 14, INK_2))
    regions(top, out)
    out += top.grid([], [0, 1, 2, 3, 4], lambda v: f"{v:.0f}", size=15, fill=INK)
    out.append(vtext(80, (top.t + top.b) / 2, "reads of r from DRAM", 14, INK_2))
    borders(top, out)
    for path, color, tag in [("AB", blue, "2 kernels"), ("F", orange, "fused")]:
        pts = [(int(r["M"]), float(r["trips_rd"]), r) for r in trips if r["path"] == path]
        out += top.series(pts, color, lambda x, y, r, tag=tag: f"{tag}, {x} tokens: read {r['dram_rd_mib']} MiB + "
                                                               f"written {r['dram_wr_mib']} MiB; reads = {y:.2f} × r")
        last = pts[-1]
        out.append(text(top.sx(last[0]) - 8, top.sy(last[1]) + (-12 if path == "AB" else 22),
                        f"{tag}: {last[1]:.1f}", 15, INK, "end", "600"))
    out.append(text(top.sx(560), top.sy(3.45), "both read x and r once: 2.0", 15, INK, "middle", "600"))
    out.append(text(top.sx(560), top.sy(3.45) + 19, "(kernel 2 re-reads r from L2)", 14, INK_2, "middle"))
    out.append(text(top.sx(9), top.sy(2.6), "too little data for", 14, INK_2, "middle"))
    out.append(text(top.sx(9), top.sy(2.6) + 18, "the DRAM counters", 14, INK_2, "middle"))

    # --- 2: kernel fusion speedup, three regions ------------------------------------------------------------------
    bot = Panel((140, 710, W - 50, 1080), X_RANGE, (0.7, 1.8))
    out.append(text(60, 690, "2. Kernel fusion: how much faster is 1 fused kernel than 2 separate kernels?", 17,
                    weight="600"))
    regions(bot, out)
    out += bot.grid([(v, "") for v, _, _ in TICKS], [0.8, 1.0, 1.2, 1.4, 1.6], lambda v: f"{v:.1f}×", size=15,
                    fill=INK)
    out.append(vtext(80, (bot.t + bot.b) / 2, "speedup = 2-kernel time ÷ fused time", 14, INK_2))
    borders(bot, out)
    out += bot.hline(1.25, "1.25× = 5 ÷ 4 trips", dash="6 5", label_x=bot.sx(0.8), above=False)
    out += bot.hline(1.0, "1.0× = no gain", label_x=bot.sx(0.8), above=False)

    for r in speed:  # lowest-highest of the separate runs
        x = bot.sx(r["M"])
        out.append(line(x, bot.sy(r["lo"]), x, bot.sy(r["hi"]), INK_2, 2))
        for v in (r["lo"], r["hi"]):
            out.append(line(x - 4, bot.sy(v), x + 4, bot.sy(v), INK_2, 1.5))
    pts = [(r["M"], r["speedup"], r) for r in speed]
    out += bot.series(pts, INK, lambda x, y, r: f"{x} tokens: median {y:.2f}x of {r['n']} runs "
                                                f"(lowest {r['lo']:.2f}x, highest {r['hi']:.2f}x)")

    def span(lo, hi):
        """Lowest and highest point (median of the runs) in a region."""
        v = [r["speedup"] for r in speed if lo <= r["M"] < hi]
        return f"points from {min(v):.2f}× to {max(v):.2f}×"

    def label(x_tokens, lines):
        y = bot.t + 24
        for i, (s_, bold) in enumerate(lines):
            out.append(text(bot.sx(x_tokens), y + i * 19, s_, 16 if i == 0 else 14, INK if bold else INK_2, "middle",
                            "600" if bold else "normal"))

    label(9, [("① Launch-bound (text generation)", True),
              ("too little data: each kernel's start-up cost dominates", False),
              (span(0, LAUNCH_END), True)])
    label(560, [("② Fits in L2 cache", True),
                ("kernel 2 re-reads r from L2", False),
                (span(LAUNCH_END, CACHE_FULL), True)])
    label(11300, [("③ Bigger than L2 cache", True), ("kernel 2 re-reads r from DRAM", False),
                  (span(CACHE_FULL + 1, 10**9), True)])
    x_axis(bot, out)
    out.append(text((bot.l + bot.r) / 2, bot.b + 76, "tokens processed at once (log scale)", 15, INK_2, "middle"))
    tot = {r["path"]: float(r["trips"]) for r in trips if int(r["M"]) == max(int(t["M"]) for t in trips)}
    foot = ["Every call starts with the L2 cache filled with zeros (256 MB written); nothing touches L2 between kernel 1 "
            f"and kernel 2. GPU clocks locked ({speed[0]['clocks']}).",
            f"Speedup: CUDA events, median of 40 calls per run; dot = median of {speed[0]['n']} separate runs, bar = "
            "lowest to highest run. Region numbers = lowest and highest dot in that region.",
            "1.25× = 5 ÷ 4: above L2 the 2-kernel path moves r-sized data 5 times (3 reads + 2 writes), the fused kernel "
            f"4 (2 + 2); Nsight Compute at the largest size: {tot['AB']:.2f} vs {tot['F']:.2f}."]
    for i, s_ in enumerate(foot):
        out.append(text(60, H - 52 + i * 18, s_, 12, INK_2))

    save(out, W, H, RES / f"fusion_simple_{speed[0]['gpu'].replace(' ', '_')}.svg")


if __name__ == "__main__":
    main()
