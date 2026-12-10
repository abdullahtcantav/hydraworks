"""Hydra tip yaw with the tube-law quick fix (structure.billow.tube_fit_min_diameter 0.1 m) over pressure.

    venv/Scripts/python.exe hydraworks/qf_sweep.py [p ...]

Billow dp 0 as sweep_causes.run_case (forced symmetry, casadi fallback, max_iter 300, watchdog).
0.55 bar = the Hydra folder (its as_config sets the key); other pressures = make_pressure_test.py folders
with the key passed through HYDRA_BILLOW_OVERRIDES. Prints added tip yaw (sec 0 chord y, deformed - built,
and in degrees), tether force, convergence.
"""
import contextlib
import io
import json
import math
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(HERE))
from sweep_causes import run_case  # noqa: E402
with contextlib.redirect_stdout(io.StringIO()):
    from compare_tip_yaw import chord_y  # noqa: E402

BUILT = chord_y(REPO / "data" / "GENETRIX-HYDRA-14M" / "aero_geometry.yaml")[0]
OVERRIDE = json.dumps({"tube_fit_min_diameter": 0.1})


def summary(name):
    log = HERE / "step2" / f"billow_cause_{name}_dp0.log"
    text = log.read_text(encoding="utf-8", errors="replace") if log.exists() else ""
    conv = bool(re.search(r"Converged\s+yes", text))
    t = re.findall(r"Tether force at kite\s+([\d.]+)", text)
    geo = next((HERE / "step2" / f"billow_cause_{name}").glob("*/aero_geometry.yaml"), None)
    if geo is None:
        return None
    y = chord_y(geo)[0]
    added = -(y - BUILT)
    deg = math.degrees(math.asin(min(1.0, -y))) - math.degrees(math.asin(-BUILT))
    return added, deg, float(t[-1]) if t else float("nan"), conv


if __name__ == "__main__":
    pressures = [float(p) for p in sys.argv[1:]] or [0.55, 0.3, 0.4, 0.2, 0.7]
    for p in pressures:
        name = f"qf_p{p:g}".replace(".", "p")
        extra = {} if p == 0.55 else {"HYDRA_KITE": f"GENETRIX-HYDRA-14M-P{p:g}BAR".replace(".", "p"),
                                     "HYDRA_BILLOW_OVERRIDES": OVERRIDE}
        status, dt = run_case(name, extra)
        s = summary(name)
        if s is None:
            print(f"{p:g} bar: {status}, {dt / 60:.1f} min, no result", flush=True)
        else:
            print(f"{p:g} bar: {status}, {dt / 60:.1f} min, added yaw {s[0]:.2f} ({s[1]:.1f} deg), "
                  f"T {s[2]:.0f} N, converged {s[3]}", flush=True)
