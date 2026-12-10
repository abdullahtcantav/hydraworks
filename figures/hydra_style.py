"""Shared figure style of the Hydra report figures (light, print).

Same look as the V3 pilot report (hydraworks/figures/style.py): the
dataviz reference palette, categorical slots in fixed order, recessive grid.
"""

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt

FIG_DIR = Path(__file__).resolve().parent
ROOT = next(p for p in FIG_DIR.parents if (p / "src" / "awetrim").is_dir())
KITE = "GENETRIX-HYDRA-14M-KCU12"
RES = ROOT / "results" / KITE

# categorical slots 1-5 (light), fixed order
BLUE, ORANGE, AQUA, YELLOW, MAGENTA = "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"
VIOLET = "#6250d6"
TEXT, TEXT2, MUTED, GRID, SURFACE = "#0b0b0b", "#52514e", "#8a8984", "#e4e3df", "#ffffff"
BAND = "#f0efec"          # neutral fill (limits, reel-in shading)
# ordinal blue ramp, steps 250..650 (light surface: start no lighter than 250)
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#256abf", "#1c5cab", "#104281"]


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE,
        "axes.edgecolor": TEXT2, "axes.labelcolor": TEXT, "text.color": TEXT,
        "xtick.color": TEXT2, "ytick.color": TEXT2,
        "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False,
        "axes.titlelocation": "left", "axes.titleweight": "bold",
        "lines.linewidth": 2, "lines.markersize": 5,
        "font.size": 10, "axes.titlesize": 10.5, "legend.frameon": False,
        "legend.fontsize": 9,
    })


def limit(ax, value, label=None, axis="y", where="right", side="above"):
    """A bound as a thin dashed ink line with a muted label (never a status color).

    ``side``: the label sits "above" or "below" the line (keep it inside the axes:
    below an upper bound, above a lower one)."""
    if axis == "y":
        ax.axhline(value, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        if label:
            x = {"right": 1.0, "left": 0.0}.get(where, where)  # or an axes fraction
            above = side == "above"
            ha = "right" if where == "right" else "left"
            ax.annotate(label, (x, value), xycoords=("axes fraction", "data"),
                        xytext=(-3 if ha == "right" else 3, 3 if above else -3),
                        textcoords="offset points", ha=ha,
                        va="bottom" if above else "top", fontsize=8, color=TEXT2,
                        bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
    else:
        ax.axvline(value, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
        if label:
            ax.annotate(label, (value, 1.0), xycoords=("data", "axes fraction"),
                        xytext=(3, -3), textcoords="offset points", ha="left", va="top",
                        fontsize=8, color=TEXT2)


def end_label(ax, x, y, text, color=TEXT, dx=4, dy=0):
    ax.annotate(text, (x, y), xytext=(dx, dy), textcoords="offset points",
                va="center", fontsize=9, color=color)


def save(fig, name):
    import time

    for ext in ("png", "pdf"):
        for attempt in range(5):  # Windows: an open preview can lock the file for a moment
            try:
                fig.savefig(FIG_DIR / f"{name}.{ext}", dpi=200, bbox_inches="tight")
                break
            except OSError:
                if attempt == 4:
                    raise
                time.sleep(1.0)
    plt.close(fig)
    print(f"wrote {FIG_DIR / name}.png/.pdf")
