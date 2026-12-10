"""C_d dip sensitivity (Oriol, 2026-12-01): a copy of the working Hydra folder whose
Masure section polars have the C_d dip between 3 and 8 deg replaced by a quadratic
fitted to C_d on 0-3 and 8-10 deg (C_l, C_m unchanged); with "linear", a straight line from
C_d(3 deg) to C_d(8 deg), which is never below the original (upper bound of the dip's effect).

    venv/Scripts/python.exe hydraworks/cd_dip/make_nodip.py [quadratic|linear]
"""
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
SRC = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12"
DST = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12-NODIP"
LO, HI = 3.0, 8.0
import sys
MODE = sys.argv[1] if len(sys.argv) > 1 else "quadratic"
if MODE == "linear":
    DST = DST.with_name(DST.name + "-LIN")

if DST.exists():
    shutil.rmtree(DST)
shutil.copytree(SRC, DST, ignore=shutil.ignore_patterns("__pycache__"))
for f in sorted((DST / "2D_polars_masure").glob("*.csv"), key=lambda p: int(p.stem)):
    d = pd.read_csv(f)
    a, cd = d["alpha"].to_numpy(), d["Cd"].to_numpy()
    fit = ((a >= 0.0) & (a <= LO)) | ((a >= HI) & (a <= 10.0))
    coef = np.polyfit(a[fit], cd[fit], 2)
    win = (a > LO) & (a < HI)
    if MODE == "linear":
        coef = np.polyfit([LO, HI], np.interp([LO, HI], a, cd), 1)
    new = np.polyval(coef, a[win])
    i6 = np.argmin(abs(a - 6.0))
    print(f"section {f.stem:>2}: Cd(6) {cd[i6]:.4f} -> {np.polyval(coef, 6.0):.4f} "
          f"(max change {np.max(new - cd[win]):+.4f})")
    d.loc[win, "Cd"] = new
    d.to_csv(f, index=False, float_format="%.6f")
print("wrote", DST)
