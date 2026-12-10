"""Figure of the tip-yaw cause sweep (sweep_causes.py): added tip yaw and tether force per suspect.

    venv/Scripts/python.exe hydraworks/plot_causes.py
"""
import contextlib
import io
import re
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
sys.path.insert(0, str(HERE))
import style  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    from compare_tip_yaw import chord_y  # noqa: E402
from sweep_causes import FAMILIES, tag  # noqa: E402

style.apply()
STEP2 = HERE / "step2"
BUILT = chord_y(REPO / "data" / "GENETRIX-HYDRA-14M" / "aero_geometry.yaml")[0]
ZERO = {"wind": 6.0, "tube": 1.0, "canopy": 1.0, "pressure": 0.5516, "br34": 0.0, "br4": 0.0, "br3": 0.0}


def result(run_dir, log):
    """(added tip yaw, tether force, converged) of one run, NaN if it left no result."""
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    conv = bool(re.search(r"Converged\s+yes", text))
    t = re.findall(r"Tether force at kite\s+([\d.]+)", text)
    geo = next(run_dir.glob("*/aero_geometry.yaml"), None) if run_dir.exists() else None
    if geo is None:
        return np.nan, np.nan, False
    return -(chord_y(geo)[0] - BUILT), float(t[-1]) if t else np.nan, conv


base = result(STEP2 / "billow_kcusweep_9p5", STEP2 / "billow_kcusweep_9p5_dp0.log")
data = {}
for fam, cases in FAMILIES.items():
    pts = [(ZERO[fam], *base)]
    for value, _ in cases:
        name = f"{fam}_{tag(value)}"
        pts.append((value, *result(STEP2 / f"billow_cause_{name}", STEP2 / f"billow_cause_{name}_dp0.log")))
    data[fam] = sorted(pts)
    for v, y, T, c in data[fam]:
        print(f"{fam:6s} {v:6g}: added tip yaw {y:.3f}, T {T:6.0f} N, converged {c}")

panels = [("wind", "wind speed [m/s]", False), ("tube", "tube stiffness factor [-]", True),
          ("pressure", "tube pressure [bar]", False),
          ("canopy", "canopy stiffness factor [-]", True), ("br", "outer TE line length change [cm]", False)]
fig, ax = plt.subplots(2, 5, figsize=(18.5, 6.5), sharey="row")
for j, (fam, xlabel, logx) in enumerate(panels):
    series = [("br34", "br3 + br4", style.BLUE), ("br4", "br4 only", style.ORANGE),
              ("br3", "br3 only", style.AQUA)] if fam == "br" else [(fam, None, style.BLUE)]
    for key, label, col in series:
        a = np.array(data[key], dtype=float)
        x = a[:, 0] * (100 if fam == "br" else 1)
        ok = a[:, 3].astype(bool)
        for i, k in enumerate((1, 2)):
            ax[i, j].plot(x[ok], a[ok, k], "-o", color=col, ms=6, mec=style.SURFACE, mew=1.5,
                          label=label if i == 0 else None)
            bad = ~ok & np.isfinite(a[:, k])
            if bad.any():                          # hollow, in the series colour: not converged
                ax[i, j].plot(x[bad], a[bad, k], "o", color=col, mfc=style.SURFACE, ms=7, mew=2,
                              ls="none")
    if fam in ("wind", "br"):
        ax[0, j].plot([], [], "o", color=style.TEXT2, mfc=style.SURFACE, ms=7, mew=2, ls="none",
                      label="open: not converged")
    for i in (0, 1):
        ax[i, j].axvline(ZERO[fam if fam != "br" else "br34"] * (100 if fam == "br" else 1),
                         color=style.TEXT2, lw=1, ls="--", zorder=0)
        if logx:
            ax[i, j].set_xscale("log", base=2)
    ax[1, j].set_xlabel(xlabel)
ax[0, 0].set_ylabel("added tip yaw [-]")
ax[1, 0].set_ylabel("tether force at kite [N]")
ax[0, 0].set_ylim(0, 0.85)
ax[0, 4].legend(loc="lower left", fontsize=8)
ax[0, 0].legend(loc="lower right", fontsize=8)
fig.suptitle("Genetrix Hydra 14m, Billow, depower 0: what turns the tip in?", y=1.0)
fig.text(0.5, -0.02, "Added tip yaw = deformed minus built y-component of the tip section's chord direction "
         "(built -0.21). Dashed: the model as it is (KCU 9.5 m, V_w 6 m/s, tubes and canopy x1, SurfPlan "
         "lines). Forced symmetry.", ha="center", color=style.TEXT2, fontsize=8.5)
fig.tight_layout()
out = HERE / "figures" / "F_hydra_tip_yaw_causes"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {out}.png")
