"""Step-1 figure of the Hydra report: the rigid-wing polar of the working model (KCU 12.2 m).

F1h_1_wing_polar: VSM, rigid built shape, wing only, V_a 20 m/s, on the VSM projected
area 10.16 m2. Masure section polars (used): results/GENETRIX-HYDRA-14M-KCU12/
aerodynamics/polars/polars.csv (step-1 example, 2026-11-18). Breukels for comparison:
hydraworks/step2_kcu12/step1/polars_breukels/polars.csv, run on the working model
(KCU 12.2 m) like the Masure polar.

    python make_step1_figures.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra_style import BLUE, ORANGE, RES, ROOT, SURFACE, TEXT, TEXT2, apply, save  # noqa: E402

MASURE = RES / "aerodynamics" / "polars" / "polars.csv"
BREUKELS = ROOT / "hydraworks" / "step2_kcu12" / "step1" / "polars_breukels" / "polars.csv"  # KCU 12.2 m (2026-11-20)


def polar(path):
    d = pd.read_csv(path)
    d = d[d.success.astype(str) == "True"]
    return d.alpha_deg.to_numpy(), d["CL@VSM_10.16m2"].to_numpy(), d["CD@VSM_10.16m2"].to_numpy()


def fig_wing_polar():
    series = [("Masure section polars (used)", polar(MASURE), BLUE, "-"),
              ("Breukels section polars (comparison)", polar(BREUKELS), ORANGE, "--")]
    fig, ax = plt.subplots(2, 2, figsize=(9.5, 7.2))
    for label, (a, cl, cd), c, ls in series:
        ax[0, 0].plot(a, cl, ls=ls, color=c, label=label)
        ax[0, 1].plot(a, cd, ls=ls, color=c)
        ax[1, 0].plot(a, cl / cd, ls=ls, color=c)
        ax[1, 1].plot(cd, cl, ls=ls, color=c)

    a, cl, cd = series[0][1]
    i = int(np.argmax(cl / cd))
    ax[1, 0].plot(a[i], cl[i] / cd[i], "o", color=BLUE, ms=8, mec=SURFACE, mew=2, zorder=5)
    ax[1, 0].annotate(f"max L/D {cl[i] / cd[i]:.2f} at {a[i]:.0f}°", (a[i], cl[i] / cd[i]),
                      xytext=(8, 8), textcoords="offset points", color=TEXT)
    j = int(np.argmax(cl))
    ax[0, 0].plot(a[j], cl[j], "o", color=BLUE, ms=8, mec=SURFACE, mew=2, zorder=5)
    ax[0, 0].annotate(f"$C_L$ max {cl[j]:.2f}\nat {a[j]:.0f}°", (a[j], cl[j]), xytext=(4, -40),
                      textcoords="offset points", ha="left", color=TEXT)

    ax[0, 0].set(xlabel="angle of attack α [deg]", ylabel="lift coefficient $C_L$ [-]")
    ax[0, 1].set(xlabel="angle of attack α [deg]", ylabel="drag coefficient $C_D$ [-]")
    ax[1, 0].set(xlabel="angle of attack α [deg]", ylabel="lift-to-drag ratio $C_L/C_D$ [-]")
    ax[1, 1].set(xlabel="drag coefficient $C_D$ [-]", ylabel="lift coefficient $C_L$ [-]")
    ax[0, 0].legend(loc="lower right")
    fig.suptitle("Genetrix Hydra 14 m: wing polar (VSM, rigid built shape, wing only)", y=0.995)
    fig.text(0.5, -0.01, "V_a = 20 m/s; coefficients on the VSM projected area 10.16 m² (SurfPlan flat area "
             "13.25 m²). No bridle, KCU or tether drag; no deformation.",
             ha="center", color=TEXT2, fontsize=9)
    fig.tight_layout()
    save(fig, "F1h_1_wing_polar")
    print(f"Masure: max L/D {cl[i] / cd[i]:.2f} at {a[i]:.0f} deg, CL max {cl[j]:.3f} at {a[j]:.0f} deg")


if __name__ == "__main__":
    apply()
    fig_wing_polar()
