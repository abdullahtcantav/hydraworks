"""Sanity check of the Hydra's Masure section polars against other airfoil models.

For the centre section (1) and the tip section (12):
  - Masure regression, as stored (2D_polars_masure/<id>.csv)
  - Breukels regression (t, kappa from the same profile)
  - NeuralFoil on the profile's .dat (xtr 0.01, as VSM's default), same Re
  - LEI-V3 section 1, CFD + NeuralFoil combined (reference shape, a different kite)
Plus the Masure model's sensitivity to lambda (the profile fit sits on lambda's lower bound 0.1).

Run from the repo root: venv/Scripts/python.exe hydraworks/check_section_polars.py
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import yaml
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics as AA

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

style.apply()
KITE = REPO / "data" / "GENETRIX-HYDRA-14M"
V3 = REPO / "data" / "LEI-V3-KITE"
ML = str(Path.home() / "ml_models" / "masure_lei")  # Masure ML models, as in masure_polars.py
OUT = HERE / "figures"
ALPHA = [-10, 31, 0.5]

geo = yaml.safe_load((KITE / "aero_geometry.yaml").read_bytes().decode("cp1252", "replace"))
info = {int(r[0]): r[2] for r in geo["wing_airfoils"]["data"]}


def polar(obj):
    return np.rad2deg(obj.alpha), np.asarray(obj.CL), np.asarray(obj.CD)


def csv(path):
    p = np.loadtxt(path, delimiter=",", skiprows=1)
    return p[:, 0], p[:, 1], p[:, 2]


def metrics(name, a, cl, cd):
    m = (a >= 0) & (a <= 5)
    slope = np.polyfit(a[m], cl[m], 1)[0]
    ld = cl / cd
    i = np.argmax(ld)
    print(f"  {name:28s} Cl(0) {np.interp(0, a, cl):5.2f}  dCl/da(0-5) {slope:.3f}/deg "
          f"({slope * 180 / np.pi:.1f}/rad)  Cd min {cd.min():.4f}  Cl/Cd max {ld[i]:5.1f} @ {a[i]:4.1f}  "
          f"Cl max {cl.max():.2f} @ {a[np.argmax(cl)]:.1f}")


rows = {}
for sec in (1, 12):
    d = info[sec]
    re = float(d["reynolds"])
    curves = {"Masure (used)": csv(KITE / d["csv_file_path"])}
    curves["Breukels"] = polar(AA.from_yaml_entry("breukels_regression",
                                                  {"t": d["t"], "kappa": d["kappa"]}, ALPHA))
    curves["NeuralFoil (.dat, xtr 0.01)"] = polar(AA.from_yaml_entry(
        "neuralfoil", {"dat_file_path": f"prof_{sec}.dat"}, ALPHA, reynolds=re, file_path=str(HERE / "aero_geometry.yaml")))
    if sec == 1:
        curves["LEI-V3 sec. 1, CFD+NF"] = csv(V3 / "2D_polars_CFD_NF_combined" / "1.csv")
    print(f"section {sec}: t {d['t']}, kappa {d['kappa']}, eta {d['eta']}, Re {re:.3g}")
    for k, v in curves.items():
        metrics(k, *v)
    rows[sec] = curves

print("Masure lambda sensitivity, section 1 params, Re 1e6 model:")
for lam in (0.1, 0.4, 0.7):
    p = {k: info[1][k] for k in ("t", "eta", "kappa", "delta", "phi")}
    p["lambda"] = lam
    metrics(f"Masure lambda {lam}", *polar(AA.from_yaml_entry(
        "masure_regression", p, ALPHA, reynolds=1e6, ml_models_dir=ML)))

colours = [style.BLUE, style.ORANGE, style.AQUA, style.TEXT2]
dashes = ["-", "--", "-.", ":"]
fig, ax = plt.subplots(2, 3, figsize=(12, 7))
for r, sec in enumerate((1, 12)):
    for (name, (a, cl, cd)), c, ls in zip(rows[sec].items(), colours, dashes):
        m = (a >= -10) & (a <= 25)
        ax[r, 0].plot(a[m], cl[m], ls, color=c, label=name)
        ax[r, 1].plot(a[m], cd[m], ls, color=c)
        ax[r, 2].plot(a[m], (cl / cd)[m], ls, color=c)
    lab = "centre" if sec == 1 else "tip"
    ax[r, 0].set(ylabel=f"section {sec} ({lab})\n$C_l$ [-]")
    ax[r, 1].set(ylabel="$C_d$ [-]")
    ax[r, 2].set(ylabel="$C_l/C_d$ [-]")
    ax[r, 0].legend(loc="lower right", fontsize=8)
for a_ in ax[1]:
    a_.set_xlabel("angle of attack α [deg]")
fig.suptitle("Genetrix Hydra 14m: section polars, Masure vs other airfoil models", y=0.995)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(OUT / f"F_hydra_section_model_check.{ext}", dpi=200, bbox_inches="tight")
print("wrote", OUT / "F_hydra_section_model_check.png")
