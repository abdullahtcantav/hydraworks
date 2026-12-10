"""Report figure: what turns the Hydra's wing tip inboard (Step-2 re-runs on the working model, summary.csv).

    venv/Scripts/python.exe hydraworks/step2_kcu12/plot_tip_yaw_causes.py

Added tip yaw in degrees: the tip section's chord turns from asin(0.21) about the vertical to asin(0.21 + a),
a = deformed minus built y-component of its chord direction (+ = inboard); mean of both tips (symmetric cases).
Writes figures/F2h_2_tip_yaw_causes.{png,pdf} and prints the table rows.
"""
import csv
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "figures"))
import hydra_style as style  # noqa: E402

B = 0.21393                      # |chord y| of the built tip section (both tips; sweep.BUILT)
rows = {r["name"]: r for r in csv.DictReader(open(HERE / "summary.csv", encoding="utf-8"))}


def deg(a):
    return np.degrees(np.arcsin(np.clip(B + a, -1, 1)) - np.arcsin(B))


def point(name):
    r = rows.get(name)
    if r is None or not r.get("tip_yaw_py"):
        return np.nan, np.nan, False
    a = 0.5 * (float(r["tip_yaw_py"]) + float(r["tip_yaw_my"]))
    return deg(a), float(r["T_N"]) if r.get("T_N") else np.nan, r.get("converged") == "yes"


def series(names_values):
    return sorted((v, *point(n)) for n, v in names_values)


def tag(x):
    return f"{x:g}".replace(".", "p").replace("-", "m")


BASE = "base_w6"
panels = [
    ("wind speed [m/s]", False, 6.0,
     [("all", style.BLUE, series([(BASE, 6.0)] + [(f"wind{tag(w)}", w) for w in (2, 3, 4.5, 9)]))]),
    ("tube stiffness factor [-]", True, 1.0,
     [("all", style.BLUE, series([(BASE, 1.0)] + [(f"tube{tag(f)}", f) for f in (0.5, 1.5, 2, 3, 4, 8)]))]),
    ("tube pressure [bar]", False, 0.55,
     [("with stopgap", style.BLUE, series([(BASE, 0.55)] + [(f"p{tag(p)}", p) for p in (0.2, 0.3, 0.4, 0.7)])),
      ("Breukels fit", style.ORANGE, series([("p0p55_nofix", 0.55)]))]),
    ("canopy stiffness factor [-]", True, 1.0,
     [("all", style.BLUE, series([(BASE, 1.0)] + [(f"canopy{tag(f)}", f) for f in (0.5, 2, 4)]))]),
    ("outer TE line length change [cm]", False, 0.0,
     [("br3 + br4", style.BLUE, series([(BASE, 0.0)] + [(f"br34_{tag(d)}", 100 * d)
                                                        for d in (-0.10, -0.05, 0.05, 0.10, 0.15, 0.20)])),
      ("br4 only", style.ORANGE, series([("br4_0p2", 20.0)])),
      ("br3 only", style.AQUA, series([("br3_0p2", 20.0)]))]),
    ("KCU depth below centre chord [m]", False, 12.2,
     [("all", style.BLUE, series([(BASE, 12.2)] + [(f"kcu{tag(d)}", d) for d in (8, 9.5, 11, 14, 17, 20, 25)]))]),
]

style.apply()
# Two blocks of three parameters; in each block the tip yaw (upper row) sits above the tether force (lower row),
# so the six parameters fit the report's text width with readable labels (was one row of six).
NCOL = 3
fig, ax = plt.subplots(4, NCOL, figsize=(10.5, 10.0), sharey="row")
for j, (xlabel, logx, zero, ser) in enumerate(panels):
    blk, c = divmod(j, NCOL)
    r_yaw, r_force = 2 * blk, 2 * blk + 1
    for label, col, pts in ser:
        a = np.array(pts, float)
        x, ok = a[:, 0], a[:, 3].astype(bool)
        for r, k in ((r_yaw, 1), (r_force, 2)):
            ax[r, c].plot(x[ok], a[ok, k], "-o" if len(a) > 1 else "o", color=col, ms=5.5, mec=style.SURFACE,
                          mew=1.2, label=None if label == "all" or r == r_force else label)
            bad = ~ok & np.isfinite(a[:, k])
            if bad.any():
                ax[r, c].plot(x[bad], a[bad, k], "o", color=col, mfc=style.SURFACE, ms=6.5, mew=1.8, ls="none")
    for r in (r_yaw, r_force):
        ax[r, c].axvline(zero, color=style.MUTED, lw=1, ls="--", zorder=0)
        if logx:
            ax[r, c].set_xscale("log", base=2)
    ax[r_force, c].set_xlabel(xlabel)
    if any(lbl != "all" for lbl, _, _ in ser):
        ax[r_yaw, c].legend(loc="lower left", fontsize=8)
for blk in range(2):
    ax[2 * blk, 0].set_ylabel("added tip yaw [deg]")
    ax[2 * blk + 1, 0].set_ylabel("tether force at kite [N]")
    ax[2 * blk, 0].set_ylim(bottom=0)
    ax[2 * blk + 1, 0].set_ylim(bottom=0)
if any(not c for _, _, _, ser in panels for _, _, pts in ser for *_, c in pts):
    ax[0, -1].plot([], [], "o", color=style.TEXT2, mfc=style.SURFACE, ms=6.5, mew=1.8, ls="none",
                   label="open: not converged")
    ax[0, -1].legend(loc="lower right", fontsize=8)
fig.tight_layout(h_pad=1.2)
out = HERE.parent / "figures" / "F2h_2_tip_yaw_causes"
for ext in ("png", "pdf"):
    fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")
print("wrote", out)
for _, _, _, ser in panels:
    for label, _, pts in ser:
        print(label, [(round(v, 3), round(y, 1), round(t), c) for v, y, t, c in pts])
