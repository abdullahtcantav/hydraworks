"""examples/2_aerostructural/run_simulation_BILLOW.py (Billow full) on the Hydra.

Inputs and aerodynamics overrides as the example (the V3 pilot's step 2): beta 0, phi 0,
chi 90 deg, r 300 m, v_r 1.5 m/s, 6 m/s uniform wind, gravity off, tapes as built,
2 panels per section, VSM base loop at 2e-6. Only the kite and the results folder
(hydraworks/step2/billow[_TAG]/<case>) differ.

    venv/Scripts/python.exe hydraworks/step2/run_billow.py [depower_m] [steering_m]

Diagnostics: HYDRA_TAG gives the run its own folder; HYDRA_BILLOW_OVERRIDES is a JSON
dict merged over structure.billow (e.g. the canopy cloth).
"""
import json
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "2_aerostructural"))
import run_simulation_BILLOW as s  # noqa: E402
from awetrim.aerostructural.case import Case  # noqa: E402
from plot_simulation import report  # noqa: E402

KITE = os.environ.get("HYDRA_KITE", "GENETRIX-HYDRA-14M-KCU12")  # the working kite; e.g. GENETRIX-HYDRA-14M for KCU 9.5 m
depower = float(sys.argv[1]) if len(sys.argv) > 1 else s.DEPOWER_TAPE_EXTENSION_M
steering = float(sys.argv[2]) if len(sys.argv) > 2 else s.STEERING_TAPE_EXTENSION_M

case = Case(
    elevation_deg=float(os.environ.get("HYDRA_ELEVATION", s.ELEVATION_DEG)),
    azimuth_deg=s.AZIMUTH_DEG,
    course_deg=s.COURSE_DEG,
    distance_radial=s.TETHER_LENGTH_M,
    speed_radial=s.REEL_OUT_SPEED_MS,
    timeder_speed_tangential=0.0,
    timeder_speed_radial=0.0,
    wind={"model": "uniform", "speed_wind_ref": float(os.environ.get("HYDRA_WIND", s.WIND_SPEED_MS))},
    power_tape_extension=depower,
    steering_tape_extension=steering,
)
overrides = {
    "coupling": {"is_with_gravity": os.environ.get("HYDRA_GRAVITY", str(int(s.WITH_GRAVITY))) == "1"},
    "aerodynamics": {"n_aero_panels_per_struc_section": 2, "gamma_loop_type": "base",
                     "allowed_error": 2e-6},
}
if "HYDRA_GATE" in os.environ:                 # coupling.loop.residual_tol_relative (G12 test)
    overrides["coupling"]["loop"] = {"residual_tol_relative": float(os.environ["HYDRA_GATE"])}
if "HYDRA_MAX_ITER" in os.environ:             # coupling.loop.max_iter (long tape walks, G11)
    overrides["coupling"].setdefault("loop", {})["max_iter"] = int(os.environ["HYDRA_MAX_ITER"])
if os.environ.get("HYDRA_CASADI_FALLBACK") == "1":  # quasi_steady_trim.casadi_fallback (G5)
    overrides["coupling"].setdefault("trim", {})["casadi_fallback"] = True
if os.environ.get("HYDRA_SYMMETRY") == "1":  # coupling.is_with_forcing_symmetry (unsteered cases)
    overrides["coupling"]["is_with_forcing_symmetry"] = True
if "HYDRA_TRIM_SOLVER" in os.environ:          # coupling.trim.solver (casadi | least_squares)
    overrides["coupling"]["trim"] = {"solver": os.environ["HYDRA_TRIM_SOLVER"]}
if "HYDRA_BILLOW_OVERRIDES" in os.environ:
    import yaml
    structure = yaml.safe_load(open(ROOT / "data" / KITE / "as_config.yaml"))["structure"]
    structure["billow"].update(json.loads(os.environ["HYDRA_BILLOW_OVERRIDES"]))
    overrides["structure"] = structure
TAG = os.environ.get("HYDRA_TAG", "")
results_dir = Path(__file__).resolve().parent / ("billow" + (f"_{TAG}" if TAG else "")) / case.folder_name()
result = s.solve_deformation(
    case,
    overrides,
    kite_name=KITE,
    project_dir=ROOT,
    results_dir=results_dir,
    system_config_path=ROOT / "data" / KITE / "system.yaml",
)
print(f"\nCase written to {result['results_dir']}")
report(result["results_dir"], open_browser=False)
