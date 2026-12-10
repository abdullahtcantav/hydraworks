"""One Step-2 Billow run of the working Hydra model (KCU 12.2 m) with the Step-3 solver settings.

    venv/Scripts/python.exe hydraworks/step2_kcu12/run_case.py NAME 'JSON-SPEC'

SPEC keys (all optional): kite (default GENETRIX-HYDRA-14M-KCU12), wind [m/s] (6), depower [m] tape extension (0),
steering [m] half-difference (0), elevation [deg] (0), gravity (false), symmetry (false), billow (dict merged over
structure.billow), aero (dict merged over the aerodynamics overrides).

Flight state as the example / Step 1: r 300 m, az 0, chi 90 deg, v_r 1.5 m/s, uniform wind.
Solver settings as identification.yaml's Billow sweep (Step 3): casadi_fallback, gamma_continuation, Aitken off with
fixed omega 0.6, max_iter 300; aerodynamics 2 panels per section, base gamma loop at 2e-6, split_provided panels.
Results: hydraworks/step2_kcu12/runs/NAME/<case folder>/.
"""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "2_aerostructural"))
import run_simulation_BILLOW as s  # noqa: E402
from awetrim.aerostructural.case import Case  # noqa: E402
from plot_simulation import report  # noqa: E402

name, spec = sys.argv[1], json.loads(sys.argv[2]) if len(sys.argv) > 2 else {}
kite = spec.get("kite", "GENETRIX-HYDRA-14M-KCU12")

case = Case(
    elevation_deg=float(spec.get("elevation", 0.0)),
    azimuth_deg=0.0,
    course_deg=90.0,
    distance_radial=300.0,
    speed_radial=float(spec.get("v_r", 1.5)),       # Step 3's sweep case uses 0
    timeder_speed_tangential=0.0,
    timeder_speed_radial=0.0,
    wind={"model": "uniform", "speed_wind_ref": float(spec.get("wind", 6.0))},
    power_tape_extension=float(spec.get("depower", 0.0)),
    steering_tape_extension=float(spec.get("steering", 0.0)),
)
aero = {"n_aero_panels_per_struc_section": 2, "gamma_loop_type": "base", "allowed_error": 2e-6,
        "spanwise_panel_distribution": "split_provided"}
aero.update(spec.get("aero", {}))
overrides = {
    "aerodynamics": aero,
    "coupling": {
        "is_with_gravity": bool(spec.get("gravity", False)),
        "is_with_forcing_symmetry": bool(spec.get("symmetry", False)),
        "trim": {"casadi_fallback": True, "gamma_continuation": True},
        "loop": {"max_iter": 300, "is_with_aitken_relaxation": False, "relaxation_factor": 0.6},
    },
}
if spec.get("billow"):
    import yaml
    structure = yaml.safe_load(open(ROOT / "data" / kite / "as_config.yaml", encoding="utf-8"))["structure"]
    structure["billow"].update(spec["billow"])
    overrides["structure"] = structure

results_dir = Path(__file__).resolve().parent / "runs" / name / case.folder_name()
result = s.solve_deformation(case, overrides, kite_name=kite, project_dir=ROOT, results_dir=results_dir,
                             system_config_path=ROOT / "data" / kite / "system.yaml")
print(f"\nCase written to {result['results_dir']}")
report(result["results_dir"], open_browser=False)
