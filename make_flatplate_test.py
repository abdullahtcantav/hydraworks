"""Test kite with a flat-plate post-stall on the Masure section polars (supervisor's aero-load question).

    venv/Scripts/python.exe hydraworks/make_flatplate_test.py   -> data/GENETRIX-HYDRA-14M-FLATPLATE/

VSM interpolates the polar tables with np.interp, so past the table's last angle (31 deg) it holds that
value: the yawed tip panels at 30-90 deg fly Masure's plateau (Cl ~1.0-1.3, Cd ~0.3). Here, per section:
  alpha <= 20 deg: Masure unchanged;  20-30 deg: smooth blend;  30-90 deg: flat plate,
  Cl = sin(2 alpha), Cd = 2 sin^2(alpha) (normal force 2 sin(alpha), 2-D plate), Cm held at Masure's 20 deg value;
and the table (and aero_geometry alpha_range) runs to 90 deg. The negative side is unchanged.
"""
import shutil
from pathlib import Path

import numpy as np

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
SRC = REPO / "data" / "GENETRIX-HYDRA-14M"
DST = REPO / "data" / "GENETRIX-HYDRA-14M-FLATPLATE"
A0, A1, AMAX = 20.0, 30.0, 90.0

DST.mkdir(exist_ok=True)
for f in ("as_config.yaml", "system.yaml", "structure.yml"):
    shutil.copy(SRC / f, DST / f)
(DST / "2D_polars_masure").mkdir(exist_ok=True)
for csv in sorted((SRC / "2D_polars_masure").glob("*.csv")):
    a, cl, cd, cm = np.loadtxt(csv, delimiter=",", skiprows=1).T
    alpha = np.arange(a[0], AMAX + 0.25, 0.5)
    cl_m, cd_m = np.interp(alpha, a, cl), np.interp(alpha, a, cd)
    cm_m = np.interp(np.minimum(alpha, A0), a, cm)
    r = np.radians(alpha)
    cl_fp, cd_fp = np.sin(2 * r), 2 * np.sin(r) ** 2
    t = np.clip((alpha - A0) / (A1 - A0), 0, 1)
    w = t * t * (3 - 2 * t)                                   # smoothstep
    out = np.c_[alpha, (1 - w) * cl_m + w * cl_fp, (1 - w) * cd_m + w * cd_fp,
                np.where(alpha <= A0, np.interp(alpha, a, cm), cm_m)]
    np.savetxt(DST / "2D_polars_masure" / csv.name, out, delimiter=",", header="alpha,Cl,Cd,Cm",
               comments="", fmt="%.6f")
text = (SRC / "aero_geometry.yaml").read_bytes().decode("utf-8", errors="strict")
assert "alpha_range: [-10, 31, 0.5]" in text
(DST / "aero_geometry.yaml").write_text(
    "# TEST copy: flat-plate post-stall above 20-30 deg (make_flatplate_test.py)\n"
    + text.replace("alpha_range: [-10, 31, 0.5]", f"alpha_range: [-10, {AMAX:g}, 0.5]"), encoding="utf-8")
p = np.loadtxt(DST / "2D_polars_masure" / "12.csv", delimiter=",", skiprows=1)
for ang in (15, 22, 25, 30, 45, 60, 90):
    i = np.argmin(abs(p[:, 0] - ang))
    print(f"sec 12 alpha {p[i, 0]:4.0f}: Cl {p[i, 1]:.2f} Cd {p[i, 2]:.2f}")
print("wrote", DST)
