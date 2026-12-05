"""Tiny SVG helpers shared by the plot_*.py scripts (log-x / linear-y panels, text, lines, markers). No dependencies.

Colors: categorical slots 1-3 and text/grid inks of a CVD-validated light-mode palette.
"""

import math
import shutil
import subprocess
from pathlib import Path

SLOT = ["#257de0", "#f47230", "#00b894"]  # categorical slots 1-3 (validated all-pairs for color-vision deficiency)
SURFACE, INK, INK_2, GRID = "#ffffff", "#191919", "#666666", "#e6e6e6"
FONT = "system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif"


def esc(s):
    return str(s).replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def text(x, y, s, size=14, fill=INK, anchor="start", weight="normal"):
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" '
            f'font-weight="{weight}" font-family="{FONT}">{esc(s)}</text>')


def vtext(x, y, s, size=14, fill=INK, weight="normal"):
    """Text rotated 90 degrees counter-clockwise, centered on (x, y): for y-axis titles."""
    return (f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="middle" font-weight="{weight}" '
            f'font-family="{FONT}" transform="rotate(-90 {x:.1f} {y:.1f})">{esc(s)}</text>')


def line(x1, y1, x2, y2, stroke=GRID, width=1.0, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{stroke}" stroke-width="{width}"{d}/>'


class Panel:
    """A plot area with a log10 x axis and a linear y axis, in pixel box (left, top, right, bottom)."""

    def __init__(self, box, x_range, y_range):
        self.l, self.t, self.r, self.b = box
        self.x0, self.x1 = (math.log10(v) for v in x_range)
        self.y0, self.y1 = y_range

    def sx(self, v):
        return self.l + (math.log10(v) - self.x0) / (self.x1 - self.x0) * (self.r - self.l)

    def sy(self, v):
        return self.b - (v - self.y0) / (self.y1 - self.y0) * (self.b - self.t)

    def grid(self, x_ticks, y_ticks, y_fmt, y_labels=True, size=12, fill=INK_2):
        out = []
        for v in y_ticks:
            out.append(line(self.l, self.sy(v), self.r, self.sy(v)))
            if y_labels:
                out.append(text(self.l - 8, self.sy(v) + size / 3, y_fmt(v), size, fill, "end"))
        for v, lab in x_ticks:
            out.append(line(self.sx(v), self.t, self.sx(v), self.b))
            out.append(text(self.sx(v), self.b + 20, lab, 12, INK_2, "middle"))
        return out

    def hline(self, v, label=None, dash=None, label_x=None, above=True):
        out = [line(self.l, self.sy(v), self.r, self.sy(v), INK_2, 1.5, dash)]
        if label:
            out.append(text(label_x or self.l + 6, self.sy(v) + (-6 if above else 15), label, 12, INK_2))
        return out

    def vline(self, v, label=None):
        out = [line(self.sx(v), self.t, self.sx(v), self.b, INK, 1.5, "3 4")]
        if label:
            out.append(text(self.sx(v) + 5, self.t + 14, label, 12, INK, weight="600"))
        return out

    def series(self, pts, color, tip):
        """pts: list of (x, y, payload). 2px line, 9px markers with a 2px surface ring, hover tooltip per marker."""
        path = " ".join(f"{'M' if i == 0 else 'L'}{self.sx(x):.1f},{self.sy(y):.1f}" for i, (x, y, _) in enumerate(pts))
        out = [f'<path d="{path}" fill="none" stroke="{color}" stroke-width="2" stroke-linejoin="round"/>']
        for x, y, p in pts:
            out.append(f'<circle cx="{self.sx(x):.1f}" cy="{self.sy(y):.1f}" r="4.5" fill="{color}" stroke="{SURFACE}" '
                       f'stroke-width="2"><title>{esc(tip(x, y, p))}</title></circle>')
        return out


def legend(x, y, items, gap=28):
    """Horizontal legend: [(color, label)], swatch line + marker + label."""
    out, cx = [], x
    for color, label in items:
        out.append(line(cx, y, cx + 20, y, color, 2))
        out.append(f'<circle cx="{cx + 10}" cy="{y}" r="4.5" fill="{color}" stroke="{SURFACE}" stroke-width="2"/>')
        out.append(text(cx + 28, y + 4, label, 13))
        cx += 28 + 7.2 * len(label) + gap
    return out


def mib_ticks(lo, hi):
    labels = {0.01: "10 KiB", 0.1: "100 KiB", 1: "1 MiB", 10: "10 MiB", 100: "100 MiB", 0.001: "1 KiB"}
    return [(v, lab) for v, lab in sorted(labels.items()) if lo <= v <= hi]


def save(parts, w, h, svg_path: Path):
    svg = [f'<svg xmlns="http://www.w3.org/2000/svg" width="{w}" height="{h}" viewBox="0 0 {w} {h}">',
           f'<rect width="{w}" height="{h}" fill="{SURFACE}"/>', *parts, "</svg>"]
    svg_path.write_text("\n".join(svg))
    print(f"SVG -> {svg_path}")
    chrome = shutil.which("google-chrome") or shutil.which("chromium")
    if chrome:  # 2x PNG for posts and READMEs
        png = svg_path.with_suffix(".png")
        subprocess.run([chrome, "--headless", "--disable-gpu", "--hide-scrollbars", "--force-device-scale-factor=2",
                        f"--window-size={w},{h}", f"--screenshot={png}", svg_path.resolve().as_uri()],
                       check=True, capture_output=True)
        print(f"PNG -> {png}")
