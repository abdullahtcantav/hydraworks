"""Tube law before / after the quick fix (structure.billow.tube_fit_min_diameter = 0.1 m), for the group.

    venv/Scripts/python.exe hydraworks/plot_tube_fix.py

Top: initial bending stiffness EI_0; bottom: limiting moment M_max. Left: against pressure for four
diameters; right: against diameter at three pressures. Solid = before (Billow's Breukels fit, gaps where
from_fit raises), dashed = after (awetrim structural_billow.tube_law with min_diameter 0.1 m).
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from awetrim.aerostructural.billow.structural_billow import tube_law

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

style.apply()
D_MIN = 0.10
P = np.linspace(0.1, 0.69, 237)
D = np.linspace(0.06, 0.16, 201)
DIAMETERS = [(0.07, style.CRITICAL), (0.0774, style.ORANGE), (0.09, style.AQUA), (0.12, style.BLUE)]
PRESSURES = [(0.3, style.AQUA), (0.55, style.BLUE), (0.69, style.ORANGE)]
QUANTITIES = [("bending_stiffness", "initial bending stiffness $EI_0$ [N m$^2$]"),
              ("moment_max", "limiting moment $M_{max}$ [N m]")]


def value(d, p, attr, fixed):
    try:
        return getattr(tube_law(d, p, D_MIN if fixed else None), attr)
    except ValueError:
        return np.nan


fig, axes = plt.subplots(2, 2, figsize=(11, 7.5))
for row, (attr, ylabel) in enumerate(QUANTITIES):
    ax_p, ax_d = axes[row]
    for d, c in DIAMETERS:
        ax_p.plot(P, [value(d, p, attr, False) for p in P], color=c, label=f"d = {d:g} m")
        if d < D_MIN:
            ax_p.plot(P, [value(d, p, attr, True) for p in P], color=c, ls="--", lw=1.5)
    for p, c in PRESSURES:
        ax_d.plot(D, [value(d, p, attr, False) for d in D], color=c, label=f"p = {p:g} bar")
        ds = D[D <= D_MIN]
        ax_d.plot(ds, [value(d, p, attr, True) for d in ds], color=c, ls="--", lw=1.5)
    ax_d.axvspan(D.min(), D_MIN, color=style.GRID, alpha=0.6, lw=0)
    for ax in (ax_p, ax_d):
        ax.set_ylabel(ylabel)
        ax.set_ylim(bottom=0)
    ax_p.set_xlabel("pressure p [bar]")
    ax_d.set_xlabel("tube diameter d [m]")
    ax_p.set_xlim(P.min(), P.max())
    ax_d.set_xlim(D.min(), D.max())
for ax in axes[0]:
    ax.plot([], [], color=style.TEXT2, label="before: Breukels fit")
    ax.plot([], [], color=style.TEXT2, ls="--", lw=1.5, label="after: fit at 0.1 m x (d/0.1)$^3$")
    ax.legend(fontsize=8, loc="upper left")
axes[0, 0].set_title("Against pressure")
axes[0, 1].set_title("Against diameter (grey: below 0.1 m)")
fig.suptitle("Billow tube law before and after the quick fix (tube_fit_min_diameter = 0.1 m)", y=1.0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"F_hydra_tube_fix.{ext}", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures" / "F_hydra_tube_fix.png")
