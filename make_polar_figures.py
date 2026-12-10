"""Polar figures of the Genetrix Hydra 14m for the group (PNG + PDF, English labels).

F_hydra_wing_polar      : 3-D wing polar (VSM, rigid built shape), Masure vs Breukels airfoils
F_hydra_section_polars  : 2-D section polars (Masure regression), centre (1) -> tip (12)

Run from the repo root: venv/Scripts/python.exe hydraworks/make_polar_figures.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from matplotlib import cm, colors

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

style.apply()
OUT = HERE / "figures"
OUT.mkdir(exist_ok=True)
KITE = REPO / "data" / "GENETRIX-HYDRA-14M"


def save(fig, name):
    for ext in ("png", "pdf"):
        fig.savefig(OUT / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {OUT / name}.png/.pdf")


# ---------------------------------------------------------------- 3-D wing polar
def wing(path):
    d = np.genfromtxt(path, delimiter=",", names=True)
    ok = d["success"] if d["success"].dtype != float else np.isfinite(d[d.dtype.names[1]])
    a, cl, cd = d["alpha_deg"], d[d.dtype.names[1]], d[d.dtype.names[2]]
    return a, cl, cd


masure = wing(HERE / "step1" / "polars" / "polars.csv")
breuk = wing(HERE / "step1" / "breukels" / "polars" / "polars.csv")
series = [("Masure regression (used)", masure, style.BLUE, "-"),
          ("Breukels (reference)", breuk, style.ORANGE, "--")]

fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.2))
for label, (a, cl, cd), c, ls in series:
    ax[0, 0].plot(a, cl, ls, color=c, label=label)
    ax[0, 1].plot(a, cd, ls, color=c)
    ax[1, 0].plot(a, cl / cd, ls, color=c)
    ax[1, 1].plot(cd, cl, ls, color=c)
a, cl, cd = masure
i = int(np.argmax(cl / cd))
ax[1, 0].plot(a[i], cl[i] / cd[i], "o", color=style.BLUE, ms=8, mec=style.SURFACE, mew=2, zorder=5)
ax[1, 0].annotate(f"max L/D {cl[i] / cd[i]:.2f} at {a[i]:.0f}°", (a[i], cl[i] / cd[i]),
                  xytext=(8, 8), textcoords="offset points", color=style.TEXT)
j = int(np.argmax(cl))
ax[0, 0].plot(a[j], cl[j], "o", color=style.BLUE, ms=8, mec=style.SURFACE, mew=2, zorder=5)
ax[0, 0].annotate(f"CL max {cl[j]:.2f}\nat {a[j]:.0f}°", (a[j], cl[j]), xytext=(4, -40),
                  textcoords="offset points", ha="left", color=style.TEXT)
ax[0, 0].set(xlabel="angle of attack α [deg]", ylabel="lift coefficient $C_L$ [-]")
ax[0, 1].set(xlabel="angle of attack α [deg]", ylabel="drag coefficient $C_D$ [-]")
ax[1, 0].set(xlabel="angle of attack α [deg]", ylabel="lift-to-drag ratio $C_L/C_D$ [-]")
ax[1, 1].set(xlabel="drag coefficient $C_D$ [-]", ylabel="lift coefficient $C_L$ [-]")
ax[0, 0].legend(loc="lower right")
fig.suptitle("Genetrix Hydra 14m: wing polar (VSM, rigid built shape, wing only)", y=0.995)
fig.text(0.5, -0.01, "Coefficients referenced to the VSM projected area 10.16 m² "
         "(SurfPlan flat area 13.25 m²). No bridle, KCU or tether drag; no deformation.",
         ha="center", color=style.TEXT2, fontsize=9)
fig.tight_layout()
save(fig, "F_hydra_wing_polar")

# ---------------------------------------------------------------- 2-D section polars
raw = (KITE / "aero_geometry.yaml").read_bytes()
try:
    geo = yaml.safe_load(raw.decode("utf-8"))
except UnicodeDecodeError:
    geo = yaml.safe_load(raw.decode("cp1252"))
chord = {int(r[0]): float(r[2]["chord"]) for r in geo["wing_airfoils"]["data"]}
ids = sorted(chord)
V_REF, RHO, MU = 20.0, 1.225, 1.81e-5          # as masure_polars.py
# one hue, light (centre) -> dark (tip); the near-white end of Blues is skipped
cmap = colors.ListedColormap(cm.Blues(np.linspace(0.35, 1.0, len(ids))))
norm = colors.BoundaryNorm(np.arange(ids[0] - 0.5, ids[-1] + 1.0), cmap.N)

fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.2))
for k in ids:
    p = np.loadtxt(KITE / "2D_polars_masure" / f"{k}.csv", delimiter=",", skiprows=1)
    al, c_l, c_d, c_m = p.T
    col = cmap(norm(k))
    ax[0, 0].plot(al, c_l, color=col, lw=1.5)
    ax[0, 1].plot(al, c_d, color=col, lw=1.5)
    ax[1, 0].plot(al, c_l / c_d, color=col, lw=1.5)
    ax[1, 1].plot(al, c_m, color=col, lw=1.5)
ax[0, 0].set(xlabel="angle of attack α [deg]", ylabel="section lift coefficient $C_l$ [-]")
ax[0, 1].set(xlabel="angle of attack α [deg]", ylabel="section drag coefficient $C_d$ [-]")
ax[1, 0].set(xlabel="angle of attack α [deg]", ylabel="$C_l/C_d$ [-]")
ax[1, 1].set(xlabel="angle of attack α [deg]", ylabel="pitching moment $C_m$ [-]")
sm = cm.ScalarMappable(norm=norm, cmap=cmap)
cb = fig.colorbar(sm, ax=ax, ticks=ids, shrink=0.85, pad=0.02)
cb.ax.set_yticklabels([f"{k}  (c {chord[k]:.2f} m, Re {RHO * V_REF * chord[k] / MU / 1e6:.1f}M)"
                       for k in ids], fontsize=8)
cb.set_label("section: 1 = centre … 12 = tip", color=style.TEXT)
fig.suptitle("Genetrix Hydra 14m: 2-D section polars (Masure regression, LEI airfoils)", y=0.995)
fig.text(0.45, -0.01, f"Re = ρVc/μ at V = {V_REF:.0f} m/s (step-1 apparent wind); "
         "interpolated in log Re between the 1e6 and 5e6 models.\n"
         "Beyond 22° the Masure model returns constant values.",
         ha="center", color=style.TEXT2, fontsize=9)
save(fig, "F_hydra_section_polars")

for k in ids:
    p = np.loadtxt(KITE / "2D_polars_masure" / f"{k}.csv", delimiter=",", skiprows=1)
    al, c_l, c_d, _ = p.T
    print(f"sec {k:2d} c {chord[k]:.3f}  Cl max {c_l.max():.2f} @ {al[c_l.argmax()]:.1f}  "
          f"Cl/Cd max {(c_l / c_d).max():.1f} @ {al[(c_l / c_d).argmax()]:.1f}  range {al[0]:.0f}..{al[-1]:.0f}")
