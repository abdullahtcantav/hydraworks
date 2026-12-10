"""Bending moment of Billow's Breukels tube fit against tube diameter, and the proposed quick fix.

    venv/Scripts/python.exe hydraworks/plot_tube_moment_diameter.py

Left: limiting moment M_max(d) at 0.3 / 0.55 / 0.69 bar (0.69 bar = the most current kite-surf tubes
handle, Jelle); solid = the fit (gaps where Billow rejects it), dashed = quick fix below 0.1 m
(fit at 0.1 m scaled with (d/0.1)^3). Right: moment-curvature law M(kappa) at 0.55 bar for small and
large tubes. Bands: the tube diameters of the LEI-V3 and the Hydra.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from billow.elements.inflatable import InflatableTubeLaw as T

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

style.apply()
D_REF = 0.10
PRESSURES = [(0.3, style.AQUA), (0.55, style.BLUE), (0.69, style.ORANGE)]
D = np.linspace(0.06, 0.20, 281)


def law(d, p):
    try:
        return T.from_fit(float(d), float(p))
    except ValueError:
        return None


def fit_mmax(d, p):
    t = law(d, p)
    return t.moment_max if t else np.nan


def quick_mmax(d, p):
    return law(D_REF, p).moment_max * (d / D_REF) ** 3 if d < D_REF else fit_mmax(d, p)


def diameters(kite):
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
    doc = yaml.safe_load((REPO / "data" / kite / "structure.yml").read_text(encoding="utf-8"))
    return np.array([r[2] for r in find(doc)])


fig, (ax, ax_z, ax_k) = plt.subplots(1, 3, figsize=(15, 4.4), gridspec_kw={"width_ratios": [1.2, 1, 1]})
for a, zoom in ((ax, False), (ax_z, True)):
    a.axvspan(D.min(), D_REF, color=style.GRID, alpha=0.6, lw=0)
    for p, c in PRESSURES:
        a.plot(D, [fit_mmax(d, p) for d in D], color=c, label=f"fit, {p} bar")
        ds = D[D <= D_REF]
        a.plot(ds, [quick_mmax(d, p) for d in ds], color=c, ls="--", lw=1.5)
    a.set_xlabel("tube diameter d [m]")
    a.set_ylabel("limiting bending moment $M_{max}$ [N m]")
for kite, label, y0 in (("LEI-V3-KITE", "LEI-V3 tubes", 0.95), ("GENETRIX-HYDRA-14M", "Hydra tubes", 0.88)):
    d = diameters(kite)
    ax.plot([d.min(), d.max()], [y0, y0], transform=ax.get_xaxis_transform(), color=style.TEXT2, lw=4,
            solid_capstyle="butt", alpha=0.5)
    ax.text(d.max() + 0.002, y0, label, transform=ax.get_xaxis_transform(), va="center", fontsize=8,
            color=style.TEXT2)
ax.plot([], [], color=style.TEXT2, ls="--", lw=1.5, label="quick fix: fit at 0.1 m x (d/0.1)$^3$")
ax.set_xlim(D.min(), D.max())
ax.set_ylim(0, 260)
ax.set_title("Limiting moment against diameter\n(grey: below the fit's stated 0.1-0.3 m range)")
ax.legend(fontsize=8, loc="upper left", bbox_to_anchor=(0.0, 0.84))
ax_z.set_xlim(0.06, 0.11)
ax_z.set_ylim(0, 50)
ax_z.axvline(0.0828, color=style.CRITICAL, lw=1)
ax_z.text(0.0822, 47, "d = 0.083 m:\nbelow, more pressure\ngives LESS moment", ha="right", va="top",
          fontsize=8, color=style.CRITICAL)
ax_z.set_title("Zoom on small tubes (solid = fit, dashed = quick fix)")
kappa = np.linspace(0, 3, 301)
for d, c in ((0.07, style.CRITICAL), (0.08, style.ORANGE), (0.10, style.AQUA), (0.15, style.BLUE)):
    t = law(d, 0.55)
    ax_k.plot(kappa, t.moment(kappa), color=c, label=f"d = {d:.2f} m, fit")
    if d < D_REF:
        ref, s = law(D_REF, 0.55), (d / D_REF) ** 3
        ax_k.plot(kappa, s * ref.moment_max * (1 - np.exp(-kappa * ref.bending_stiffness / ref.moment_max)),
                  color=c, ls="--", lw=1.5)
ax_k.plot([], [], color=style.TEXT2, ls="--", lw=1.5, label="quick fix")
ax_k.set_xlabel("curvature $\\kappa$ [1/m]")
ax_k.set_ylabel("bending moment M [N m]")
ax_k.set_title("Moment-curvature law at 0.55 bar")
ax_k.legend(fontsize=8, loc="center right")
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"F_hydra_tube_moment_diameter.{ext}", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures" / "F_hydra_tube_moment_diameter.png")
