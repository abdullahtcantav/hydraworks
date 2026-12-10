"""Masure regression polars for the Hydra, written as per-section polar tables.

    venv/Scripts/python.exe hydraworks/masure_polars.py

The group's choice (2026-11-12, Oriol Cayon / Roland Schmehl): Kasper Masure's ML
regression of LEI airfoils (Poland, Masure, Schmehl; models on Zenodo, record 16925759),
trained on 2D RANS CFD. VSM implements it (``masure_regression``), but AWETrim builds its
VSM bodies without ``ml_models_dir``, so the polars are evaluated ONCE here and written as
``polars`` tables, the format the LEI-V3's CFD+NF polars use. AWETrim needs no change, and
no run has to load the 2.3 GB models.

- Shape parameters per section (t, eta, kappa, delta, lambda, phi): the adapter's, as
  ``data/GENETRIX-HYDRA-14M/aero_geometry.yaml`` (Breukels) carries them.
- Reynolds number per section at the operating point: Re = rho V c / mu with
  V = V_REF, c the section chord. The models exist at Re 1e6, 5e6 and 2e7. Each
  coefficient is interpolated linearly in log10(Re) between the 1e6 and 5e6 models,
  and clamped at their ends.

Writes data/GENETRIX-HYDRA-14M/2D_polars_masure/<id>.csv (alpha [deg], Cl, Cd, Cm) and
data/GENETRIX-HYDRA-14M/aero_geometry_masure.yaml; the Breukels file is kept as
aero_geometry_breukels.yaml.
"""
import gc
from pathlib import Path

import numpy as np
import yaml
from VSM.core.AirfoilAerodynamics import AirfoilAerodynamics

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
KITE = ROOT / "data" / "GENETRIX-HYDRA-14M"
ML_MODELS_DIR = Path.home() / "ml_models" / "masure_lei"
OUT_DIR = KITE / "2D_polars_masure"

V_REF = 20.0           # m/s, apparent wind of the step-1 trim (v_tau 19.3 m/s)
RHO, MU = 1.225, 1.81e-5
RE_MODELS = (1e6, 5e6)
ALPHA_RANGE = [-10.0, 31.0, 0.5]   # deg, as the adapter's file
PARAMS = ("t", "eta", "kappa", "delta", "lambda", "phi")

src_path = KITE / "aero_geometry_breukels.yaml"
if not src_path.exists():
    (KITE / "aero_geometry.yaml").replace(src_path)
# the adapter writes Windows text (cp1252); the file was converted to UTF-8 on 2026-11-12,
# because the wireframe driver reads it as UTF-8
geom = yaml.safe_load(open(src_path, encoding="utf-8"))

OUT_DIR.mkdir(exist_ok=True)
lo, hi = np.log10(RE_MODELS[0]), np.log10(RE_MODELS[1])
sections = geom["wing_airfoils"]["data"]
assert all(kind == "breukels_regression" for _, kind, _ in sections)

# One model in memory at a time (each is ~2.3 GB): all sections at one Re, then free it.
raw = {}                                           # (airfoil_id, Re) -> (alpha, CL, CD, CM)
for r in RE_MODELS:
    for airfoil_id, _, info in sections:
        p = AirfoilAerodynamics.from_yaml_entry("masure_regression", {k: info[k] for k in PARAMS},
                                                ALPHA_RANGE, reynolds=r, ml_models_dir=str(ML_MODELS_DIR))
        raw[airfoil_id, r] = (np.rad2deg(p.alpha), p.CL, p.CD, p.CM)
    AirfoilAerodynamics._masure_model_cache.clear()
    gc.collect()
    print(f"Re {r:g}: {len(sections)} sections done")

new_rows = []
print(f"{'id':>3} {'chord':>6} {'Re':>9} {'w(5e6)':>7}  " + " ".join(f"{p:>6}" for p in PARAMS))
for airfoil_id, kind, info in sections:
    params = {p: info[p] for p in PARAMS}
    re = RHO * V_REF * info["chord"] / MU
    w = float(np.clip((np.log10(re) - lo) / (hi - lo), 0.0, 1.0))
    a0, a1 = raw[airfoil_id, RE_MODELS[0]], raw[airfoil_id, RE_MODELS[1]]
    alpha = a0[0]
    cl, cd, cm = ((1 - w) * a0[i] + w * a1[i] for i in (1, 2, 3))
    np.savetxt(OUT_DIR / f"{airfoil_id}.csv", np.c_[alpha, cl, cd, cm], delimiter=",",
               header="alpha,Cl,Cd,Cm", comments="", fmt="%.6f")
    new_rows.append([airfoil_id, "polars", {
        "csv_file_path": f"2D_polars_masure/{airfoil_id}.csv",
        "source": "masure_regression", "reynolds": float(round(re, -3)), **params,
        "chord": info["chord"], "dat_file_path": info.get("dat_file_path")}])
    print(f"{airfoil_id:>3} {info['chord']:6.3f} {re:9.3g} {w:7.2f}  "
          + " ".join(f"{params[p]:6.3g}" for p in PARAMS))

out = dict(geom)
out["wing_airfoils"] = {k: v for k, v in geom["wing_airfoils"].items() if k not in ("data",)}
out["wing_airfoils"]["data"] = new_rows
# aero_geometry.yaml is the file AWETrim reads: the Masure one, the group's choice
for name in ("aero_geometry_masure.yaml", "aero_geometry.yaml"):
    with open(KITE / name, "w", encoding="utf-8") as f:
        f.write("# Masure regression polars (hydraworks/masure_polars.py), tabulated per section.\n"
                "# The Breukels version: aero_geometry_breukels.yaml.\n")
        yaml.safe_dump(out, f, sort_keys=False, default_flow_style=None)
print(f"wrote {OUT_DIR}, aero_geometry_masure.yaml and aero_geometry.yaml (= Masure)")
