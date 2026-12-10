"""Figure of the KCU-distance sweep (sweep_kcu_depth.py): tip yaw, tether force and pitch vs KCU depth.

    venv/Scripts/python.exe hydraworks/plot_kcu_sweep.py
"""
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
import contextlib, io  # noqa: E401,E402
with contextlib.redirect_stdout(io.StringIO()):      # its table prints on import (no argv: empty)
    from compare_tip_yaw import chord_y  # noqa: E402

style.apply()
CASE = "el0_az0_chi90_r300_vr1.5_vw6_g0_depower_p0000mm_steer_p0000mm"
PHOTO = (11.6, 13.9, 12.2)        # photo_estimate.py: range and median, KCU below the wing top [m]
REPORT = 9.5


def number(text, label):
    m = re.findall(rf"{label}\s+(-?[\d.]+)", text)
    return float(m[-1]) if m else np.nan


rows = []
for log in sorted((HERE / "step2").glob("billow_kcusweep_*_dp0.log")):
    tag = log.name[len("billow_kcusweep_"):-len("_dp0.log")]
    d = float(tag.replace("p", "."))
    text = log.read_text(encoding="utf-8", errors="replace")
    res = HERE / "step2" / f"billow_kcusweep_{tag}" / CASE
    conv = bool(re.search(r"Converged\s+yes", text))
    if not (res / "aero_geometry.yaml").exists():
        rows.append((d, np.nan, np.nan, np.nan, np.nan, False))
        continue
    kite = REPO / "data" / f"GENETRIX-HYDRA-14M-KCUSWEEP-{tag}"
    built, deformed = chord_y(kite / "aero_geometry.yaml")[0], chord_y(res / "aero_geometry.yaml")[0]
    rows.append((d, deformed - built, number(text, "Tether force at kite"),
                 number(text, r"Pitch \(attitude vs built shape\)"), np.nan, conv))
rows.sort()
D = np.array([r[0] for r in rows])
yaw = -np.array([r[1] for r in rows])                 # added inboard yaw (positive)
T = np.array([r[2] for r in rows])
pitch = np.array([r[3] for r in rows])
ok = np.array([r[5] for r in rows])
for r, y in zip(rows, yaw):
    print(f"KCU {r[0]:5.1f} m: added tip yaw {y:.3f}, T {r[2]:6.0f} N, pitch {r[3]:6.2f} deg, converged {r[5]}")

fig, ax = plt.subplots(1, 3, figsize=(12, 3.8))
for a, v, lab in zip(ax, (yaw, T, pitch),
                     ("added tip yaw, chord y-component [-]", "tether force at kite [N]",
                      "pitch vs built shape [deg]")):
    a.axvspan(PHOTO[0], PHOTO[1], color=style.GRID, zorder=0)
    a.axvline(REPORT, color=style.TEXT2, lw=1, ls="--", zorder=1)
    a.plot(D[ok], v[ok], "-o", color=style.BLUE, ms=6, mec=style.SURFACE, mew=1.5, zorder=3)
    if (~ok).any():
        a.plot(D[~ok], v[~ok], "x", color=style.CRITICAL, ms=8, mew=2, zorder=3, label="not converged")
    a.set(xlabel="KCU depth below the centre chord [m]", ylabel=lab)
ax[0].set_ylim(0, max(0.8, np.nanmax(yaw) * 1.1))
ax[0].annotate("report 9.5 m", (REPORT, 0.05), xytext=(4, 0), textcoords="offset points",
               color=style.TEXT2, fontsize=8)
ax[0].annotate("photos\n11.6-13.9 m", (PHOTO[1], 0.05), xytext=(4, 0), textcoords="offset points",
               color=style.TEXT2, fontsize=8)
if (~ok).any():
    ax[1].legend(loc="lower right", fontsize=8)
fig.suptitle("Genetrix Hydra 14m, Billow, depower 0: KCU distance (bridle length) sweep", y=1.02)
fig.text(0.5, -0.04, "Added tip yaw = deformed minus built y-component of the tip section's chord direction "
         "(built -0.21). V3 KCU side, KCU at x/c 0.51; forced symmetry; V_w 6 m/s, gravity off.",
         ha="center", color=style.TEXT2, fontsize=8.5)
fig.tight_layout()
out = HERE / "figures" / "F_hydra_kcu_sweep"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
print(f"wrote {out}.png")
