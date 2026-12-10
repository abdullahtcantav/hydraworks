"""VSM polars of the Hydra 14m wing from the SurfplanAdapter output (wing only:
no bridle, no KCU), on AWETrim's VSM settings.

    venv/Scripts/python.exe hydraworks/vsm_polar.py

Variants (adapter_out/):
- breukels:            all 24 sections, Breukels LEI regression (adapter t, kappa);
                       the tip folds back, so the Anderson loop is used
- breukels_notip:      outermost section pair dropped (no fold), base loop
- neuralfoil_notip:    same mesh, NeuralFoil on the SurfPlan profiles
                       (xxxlarge, transition forced at 1 % chord: the LE tube trips it)
Writes adapter_out/vsm_polar.csv and vsm_polar.png.
"""
import csv
import logging
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from VSM.core.BodyAerodynamics import BodyAerodynamics

from awetrim.aerodynamics.vsm_settings import make_vsm_solver, vsm_body_kwargs

HERE = Path(__file__).resolve().parent
OUT = HERE / "adapter_out"
V = 10.0
ALPHAS = np.arange(-4, 22.5, 1.0)
VARIANTS = {
    "breukels": ("aero_geometry_breukels.yaml", "anderson"),
    "breukels_notip": ("aero_geometry_breukels_notip.yaml", "base"),
    "neuralfoil_notip": ("aero_geometry_neuralfoil_notip.yaml", "base"),
}


class NotConverged(logging.Handler):
    count = 0

    def emit(self, record):
        if "NOT Converged" in record.getMessage():
            NotConverged.count += 1


logging.getLogger().addHandler(NotConverged())
rows = []
for name, (geom, loop) in VARIANTS.items():
    body = BodyAerodynamics.instantiate(n_panels=40, file_path=str(OUT / geom), **vsm_body_kwargs())
    solver = make_vsm_solver(gamma_loop_type=loop)
    for a in ALPHAS:
        NotConverged.count = 0
        body.va_initialize(V, a, 0.0)
        r = solver.solve(body)
        rows.append({"variant": name, "alpha_deg": a, "cl": r["cl"], "cd": r["cd"],
                     "converged": NotConverged.count == 0})
    best = max((x for x in rows if x["variant"] == name), key=lambda x: x["cl"] / x["cd"])
    clmax = max((x for x in rows if x["variant"] == name), key=lambda x: x["cl"])
    n_bad = sum(not x["converged"] for x in rows if x["variant"] == name)
    print(f"{name:18s} L/D max {best['cl']/best['cd']:.2f} at {best['alpha_deg']:.0f} deg | "
          f"CLmax {clmax['cl']:.3f} at {clmax['alpha_deg']:.0f} deg | not converged {n_bad}/{len(ALPHAS)}")

with open(OUT / "vsm_polar.csv", "w", newline="") as handle:
    writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)

fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
for name in VARIANTS:
    r = [x for x in rows if x["variant"] == name]
    a = np.array([x["alpha_deg"] for x in r]); cl = np.array([x["cl"] for x in r]); cd = np.array([x["cd"] for x in r])
    ax[0].plot(a, cl, "o-", ms=3, label=name)
    ax[1].plot(a, cd, "o-", ms=3)
    ax[2].plot(a, cl / cd, "o-", ms=3)
for axis, lab in zip(ax, ("$C_L$", "$C_D$", "$C_L/C_D$")):
    axis.set_xlabel(r"$\alpha$ [deg]"); axis.set_ylabel(lab); axis.grid(alpha=0.3)
ax[0].legend(fontsize=8)
fig.suptitle("Hydra 14m wing (VSM, wing only, no bridle/KCU), airfoil model and tip variants")
fig.tight_layout()
fig.savefig(OUT / "vsm_polar.png", dpi=120)
