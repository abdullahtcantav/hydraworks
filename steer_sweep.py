"""Step 2 steering on the Hydra (Billow full, tube fix on, no forced symmetry: steering is asymmetric).

    venv/Scripts/python.exe hydraworks/steer_sweep.py

Cases: steering half-difference +0.05 / +0.10 / +0.20 / -0.10 m at KCU 9.5 m, +0.10 m at KCU 12.2 m
(GENETRIX-HYDRA-14M-KCU12, tube fix passed by override). Depower 0, el 0, gravity off, 6 m/s (the example's
state). Stops a run whose residual exceeds 1e6 N or that passes 30 min. Prints the summary rows and the
added inboard yaw of both tips (chord direction, deformed - built, + = inboard).
"""
import contextlib
import io
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(HERE))
with contextlib.redirect_stdout(io.StringIO()):
    from compare_tip_yaw import chord_y  # noqa: E402

PY = REPO / "venv" / "Scripts" / "python.exe"
STEP = re.compile(r"(\d+)/300 \[[^,]*,[^,]*, res=([0-9.eE+]+)N")
ROWS = ("Converged", "Tether force at kite", "Course rate", "Turn radius", "Sideslip", "Roll (attitude vs built shape)",
        "Yaw (attitude vs built shape)", "Angle of attack", "Slack bridle lines", "Coupled iterations")
BUILT = chord_y(REPO / "data" / "GENETRIX-HYDRA-14M" / "aero_geometry.yaml")
CASES = [("st+0p05", 0.05, {}), ("st+0p10", 0.10, {}), ("st+0p20", 0.20, {}), ("st-0p10", -0.10, {}),
         ("kcu12_st+0p10", 0.10, {"HYDRA_KITE": "GENETRIX-HYDRA-14M-KCU12",
                                  "HYDRA_BILLOW_OVERRIDES": json.dumps({"tube_fit_min_diameter": 0.1})})]


def run(name, steering, extra):
    log = HERE / "step2" / f"billow_steer_{name}.log"
    env = dict(os.environ, HYDRA_TAG=f"steer_{name}", HYDRA_CASADI_FALLBACK="1", HYDRA_MAX_ITER="300", **extra)
    env.pop("HYDRA_SYMMETRY", None)
    t0, status = time.time(), "finished"
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([str(PY), str(HERE / "step2" / "run_billow.py"), "0", str(steering)], env=env,
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
        while p.poll() is None:
            time.sleep(10)
            steps = STEP.findall(log.read_text(encoding="utf-8", errors="replace")[-6000:].replace("\r", "\n"))
            if steps and float(steps[-1][1]) > 1e6:
                status = f"diverged (res {float(steps[-1][1]):.3g} N at it. {steps[-1][0]})"
            if time.time() - t0 > 30 * 60:
                status = "timeout (30 min)"
            if status != "finished":
                p.kill()
                break
    text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    rows = {r: m.group(1).strip() for r in ROWS
            if (m := list(re.finditer(rf"^\s+{re.escape(r)}\s{{2,}}(.+)$", text, re.M)) and
                list(re.finditer(rf"^\s+{re.escape(r)}\s{{2,}}(.+)$", text, re.M))[-1])}
    geo = next((HERE / "step2" / f"billow_steer_{name}").glob("*/aero_geometry.yaml"), None)
    tips = ""
    if geo is not None:
        y = chord_y(geo)
        tips = f"tip yaw +y {-(y[0] - BUILT[0]):.2f}, -y {y[-1] - BUILT[-1]:.2f}"
    print(f"{name}: {status}, {(time.time() - t0) / 60:.1f} min | " + " | ".join(f"{k}: {v}" for k, v in rows.items())
          + f" | {tips}", flush=True)


if __name__ == "__main__":
    for name, steering, extra in CASES:
        run(name, steering, extra)
