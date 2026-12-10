"""Billow's Breukels tube fit (InflatableTubeLaw.from_fit) over the Hydra's tube sizes.

    venv/Scripts/python.exe hydraworks/plot_tube_fit.py

Left: limiting moment M_max(p); middle: initial bending stiffness EI_0(p); right: the Hydra's
tube diameters against the diameter where M_max's p^2 coefficient (C1 r + C2) changes sign.
Values the fit returns as non-physical (Billow raises) are left out of the curves.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from billow.elements.inflatable import BENDING_COEFFICIENTS as B

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

style.apply()
D_SIGN = 2 * (-B["C2"] / B["C1"])  # 0.0828 m: below it M_max falls with p
P = np.linspace(0.1, 1.0, 181)
DIAMETERS = [(0.072, style.CRITICAL), (0.0774, style.ORANGE), (0.10, style.AQUA), (0.15, style.BLUE)]
P_FILE = 0.5516  # bar, SurfPlan's 8 psi, the Hydra structure.yml


def fit(d, p):
    """(M_max, EI_0) of the Breukels fit, NaN where Billow rejects it."""
    r = 0.5 * d
    m = (B["C1"] * r + B["C2"]) * p**2 + (B["C3"] * r**3 + B["C4"])
    s = (B["C5"] * r**5 + B["C6"]) * p + (B["C7"] * r + B["C8"])
    bad = (m <= 0) | (s <= 0)
    return np.where(bad, np.nan, m), np.where(bad, np.nan, s / 3.0)


def tube_diameters(path):
    def find(o):
        if isinstance(o, dict):
            if o.get("headers", [])[:4] == ["name", "bodies", "diameter", "pressure"]:
                return o["data"]
            o = list(o.values())
        if isinstance(o, list):
            for v in o:
                r = find(v)
                if r:
                    return r
    return np.array([row[2] for row in find(yaml.safe_load(path.read_text(encoding="utf-8")))])


fig, (ax_m, ax_k, ax_d) = plt.subplots(1, 3, figsize=(12, 3.6))
for d, c in DIAMETERS:
    m, k = fit(d, P)
    ax_m.plot(P, m, color=c, label=f"d = {d:.3f} m")
    ax_k.plot(P, k, color=c)
for ax in (ax_m, ax_k):
    ax.axvline(P_FILE, color=style.TEXT2, lw=1, ls="--")
    ax.set_xlabel("pressure p [bar]")
ax_m.text(P_FILE, ax_m.get_ylim()[1], " 0.55 bar (file)", va="top", fontsize=8, color=style.TEXT2)
ax_m.set_ylabel("limiting moment $M_{max}$ [N m]")
ax_m.set_title("Limiting moment")
ax_m.legend(fontsize=8)
ax_k.set_ylabel("initial bending stiffness $EI_0$ [N m$^2$]")
ax_k.set_title("Initial bending stiffness")

d = tube_diameters(REPO / "data" / "GENETRIX-HYDRA-14M" / "structure.yml")
ax_d.hist(d, bins=np.arange(0.065, 0.155, 0.005), color=style.BLUE)
ax_d.axvline(D_SIGN, color=style.CRITICAL, lw=1.5)
ax_d.axvline(0.10, color=style.TEXT2, lw=1, ls="--")
ax_d.text(D_SIGN, ax_d.get_ylim()[1], f" {D_SIGN:.3f} m: $M_{{max}}$\n falls with p below", va="top",
          fontsize=8, color=style.CRITICAL)
ax_d.text(0.10, ax_d.get_ylim()[1] * 0.7, " 0.1 m: lower end of\n the stated range", va="top",
          fontsize=8, color=style.TEXT2)
ax_d.set_xlabel("tube diameter [m]")
ax_d.set_ylabel("Hydra tube elements")
ax_d.set_title(f"Hydra tubes: {np.sum(d < 0.1)}/{d.size} below 0.1 m, {np.sum(d < D_SIGN)} below {D_SIGN:.3f} m")
ax_d.title.set_fontsize(9)
fig.suptitle("Billow's Breukels tube fit (InflatableTubeLaw.from_fit) at the Hydra's tube sizes", y=1.02)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"F_hydra_tube_fit.{ext}", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures" / "F_hydra_tube_fit.png")
