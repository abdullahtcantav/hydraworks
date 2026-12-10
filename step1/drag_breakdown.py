"""CD breakdown of the frozen-shape polar (wing / bridle lines / KCU), Hydra vs V3.

    venv/Scripts/python.exe hydraworks/step1/drag_breakdown.py
"""
import copy
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import numpy as np
import yaml

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "1_aerodynamics"))
from common import load_kite  # noqa: E402
import compute_polars as cp  # noqa: E402
from awetrim.aerostructural.aerodynamic_vsm import run_frozen_geometry_alpha_sweep  # noqa: E402

ALPHA = np.array([4.0, 8.0, 12.0])
VARIANTS = {
    "full": {},
    "no KCU": {"is_with_kcu_drag": False},
    "wing only": {"is_with_kcu_drag": False, "is_with_aero_bridle": False},
}
for kite_name in ("LEI-V3-KITE", "GENETRIX-HYDRA-14M"):
    aero = yaml.safe_load(open(ROOT / "data" / kite_name / "as_config.yaml"))["aerodynamics"]
    res = {}
    for label, change in VARIANTS.items():
        block = copy.deepcopy(aero)
        block.update(change)
        kite = load_kite(kite_name, cp.CASE, shape="built", overrides={"aerodynamics": block})
        rows = run_frozen_geometry_alpha_sweep(kite.body, kite.solver, va_magnitude=20.0,
                                               alpha_values_deg=ALPHA)
        res[label] = np.array([[r["cl"], r["cd"]] for r in rows])
        area = float(kite.body.wings[0].compute_projected_area())
    print(f"\n{kite_name} (VSM projected area {area:.2f} m2)")
    print(f"{'alpha':>6} {'CL':>7} {'CD full':>8} {'CD KCU':>8} {'CD bridle':>9} {'CD wing':>8} {'L/D full':>8} {'L/D wing':>8}")
    for i, a in enumerate(ALPHA):
        f, n, w = res["full"][i], res["no KCU"][i], res["wing only"][i]
        print(f"{a:6.1f} {f[0]:7.3f} {f[1]:8.4f} {f[1]-n[1]:8.4f} {n[1]-w[1]:9.4f} {w[1]:8.4f} "
              f"{f[0]/f[1]:8.2f} {w[0]/w[1]:8.2f}")
