"""examples/2_aerostructural/run_simulation_PSM.py (wireframe) on the Hydra.

Inputs as the example (the V3 pilot's step 2): beta 0, phi 0, chi 90 deg, r 300 m,
v_r 1.5 m/s, 6 m/s uniform wind, gravity off, tapes as built. Only the kite and the
results folder (hydraworks/step2/wireframe/<case>) differ.

    venv/Scripts/python.exe hydraworks/step2/run_wireframe.py [depower_m] [steering_m]
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "2_aerostructural"))
import run_simulation_PSM as s  # noqa: E402
from awetrim.aerostructural.case import Case  # noqa: E402
from awetrim.aerostructural.wireframe.driver import solve_deformation_reduced_fem  # noqa: E402
from plot_simulation import report  # noqa: E402

KITE = os.environ.get("HYDRA_KITE", "GENETRIX-HYDRA-14M-KCU12")
depower = float(sys.argv[1]) if len(sys.argv) > 1 else s.DEPOWER_TAPE_EXTENSION_M
steering = float(sys.argv[2]) if len(sys.argv) > 2 else s.STEERING_TAPE_EXTENSION_M

case = Case(
    elevation_deg=s.ELEVATION_DEG,
    azimuth_deg=s.AZIMUTH_DEG,
    course_deg=s.COURSE_DEG,
    distance_radial=s.TETHER_LENGTH_M,
    speed_radial=s.REEL_OUT_SPEED_MS,
    timeder_speed_tangential=0.0,
    timeder_speed_radial=0.0,
    wind={"model": "uniform", "speed_wind_ref": s.WIND_SPEED_MS},
    power_tape_extension=depower,
    steering_tape_extension=steering,
)
TAG = os.environ.get("HYDRA_TAG", "")          # diagnostic runs: own folder
results_dir = Path(__file__).resolve().parent / "runs" / f"psm_{TAG or KITE}" / case.folder_name()
overrides = {"coupling": {"is_with_gravity": s.WITH_GRAVITY}}
if "HYDRA_CONTRACTION" in os.environ:          # aerodynamics.billowing.contraction
    import yaml
    aero = yaml.safe_load(open(ROOT / "data" / KITE / "as_config.yaml"))["aerodynamics"]
    aero["billowing"] = {"contraction": float(os.environ["HYDRA_CONTRACTION"])}
    overrides["aerodynamics"] = aero
result = solve_deformation_reduced_fem(
    case,
    overrides,
    kite_name=KITE,
    project_dir=ROOT,
    results_dir=results_dir,
    system_config_path=ROOT / "data" / KITE / "system.yaml",
)
print(f"\nCase written to {result['results_dir']}")
report(result["results_dir"], open_browser=False)
