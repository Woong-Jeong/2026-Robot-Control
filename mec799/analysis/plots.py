"""Shared figure style for the report (IEEE two-column: 3.5 in single column, 7.16 in double).

Colour by entity, fixed order (validated categorical palette, adjacent-pair CVD dE >= 11.8):
controllers C0..C5 always take slots 1..6, so a controller keeps its colour in every figure.
Measured data is drawn in neutral ink, models/controllers in their slot colour, and every
multi-series axis carries a legend plus a line-style secondary encoding (grey-scale print).
"""
from __future__ import annotations

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

SLOTS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
STYLES = ["-", "--", "-.", ":", (0, (5, 1, 1, 1)), (0, (3, 1, 1, 1, 1, 1))]
# ordinal variants of one controller (e.g. the DOB bandwidth sweep of C5) share its hue, light -> dark
C5_RAMP = ["#7fcf8b", "#3daf4f", "#008a17", "#005c0f"]
INK = "#191919"
INK2 = "#666666"
GRID = "#e7e7e7"
AXIS = "#c2c2c2"
DATA = "#8a8a8a"       # measured data / ETFE points (neutral, not a series hue)

COL_W = 3.5
PAGE_W = 7.16

CONTROLLERS = ["C0", "C1", "C2", "C3", "C4", "C5"]


def color(i: int) -> str:
    return SLOTS[i]


def ctrl_style(name: str) -> dict:
    i = CONTROLLERS.index(name) if name in CONTROLLERS else 6
    return dict(color=SLOTS[i], ls=STYLES[i % len(STYLES)], lw=1.0)


def setup():
    plt.rcParams.update({
        "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight", "savefig.pad_inches": 0.02,
        "font.size": 7.5, "axes.titlesize": 7.5, "axes.labelsize": 7.5, "legend.fontsize": 6.5,
        "xtick.labelsize": 6.5, "ytick.labelsize": 6.5,
        "font.family": "sans-serif", "mathtext.fontset": "dejavusans",
        "axes.edgecolor": AXIS, "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
        "text.color": INK, "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.5, "grid.linestyle": "-",
        "axes.spines.top": False, "axes.spines.right": False,
        "lines.linewidth": 1.0, "lines.solid_capstyle": "round", "lines.solid_joinstyle": "round",
        "legend.frameon": False, "legend.handlelength": 2.2,
        "axes.prop_cycle": plt.cycler(color=SLOTS[:6]),
    })


def fig(w=COL_W, h=2.4, nrows=1, ncols=1, **kw):
    setup()
    return plt.subplots(nrows, ncols, figsize=(w, h), constrained_layout=True, **kw)


def save(f, path):
    from pathlib import Path
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    f.savefig(p.with_suffix(".pdf"))
    f.savefig(p.with_suffix(".png"))
    plt.close(f)
