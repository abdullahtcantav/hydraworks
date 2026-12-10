"""Tip-yaw cause sweep of the Hydra: one family per suspect, Billow dp 0, KCU 9.5 m, with a watchdog.

Families (the zero point of each is the KCU-sweep run at 9.5 m, step2/billow_kcusweep_9p5/):
  wind   - wind speed [m/s] (load)               HYDRA_WIND
  tube   - structure.billow.tube_stiffness_factor  HYDRA_BILLOW_OVERRIDES
  canopy - structure.billow.canopy_stiffness x f  HYDRA_BILLOW_OVERRIDES
  br34 / br4 / br3 - rest-length change [m] of the outer TE lines (make_br_test.py folders)
Every run: forced symmetry, casadi_fallback, max_iter 300 -> step2/billow_cause_<family>_<value>/.
The watchdog (as sweep_kcu_depth.py) kills a diverging run and records it.

    venv/Scripts/python.exe hydraworks/sweep_causes.py [family ...]
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from sweep_kcu_depth import PY, REPO, STEP  # noqa: E402

CANOPY_STIFFNESS = 127500.0      # as_config structure.billow (the V3 cloth)


def br_kite(prefix, dl):
    return f"GENETRIX-HYDRA-14M-{prefix}{'P' if dl >= 0 else 'M'}{round(abs(dl) * 100):02d}"


FAMILIES = {
    "wind": [(v, {"HYDRA_WIND": str(v)}) for v in (2.0, 3.0, 4.5, 9.0)],
    "tube": [(f, {"HYDRA_BILLOW_OVERRIDES": json.dumps({"tube_stiffness_factor": f})})
             for f in (0.5, 1.5, 2.0, 3.0, 4.0, 8.0)],
    "canopy": [(f, {"HYDRA_BILLOW_OVERRIDES": json.dumps({"canopy_stiffness": f * CANOPY_STIFFNESS})})
               for f in (0.5, 2.0, 4.0)],
    "br34": [(dl, {"HYDRA_KITE": br_kite("BR34", dl)}) for dl in (-0.10, -0.05, 0.05, 0.10, 0.15, 0.20)],
    "pressure": [(p, {"HYDRA_KITE": f"GENETRIX-HYDRA-14M-P{p:g}BAR".replace(".", "p")})   # bar,
                 for p in (0.2, 0.3, 0.4, 0.7, 0.85, 1.0)],                             # make_pressure_test.py
    "br4": [(0.20, {"HYDRA_KITE": br_kite("BR4", 0.20)})],
    "br3": [(0.20, {"HYDRA_KITE": br_kite("BR3", 0.20)})],
}


def tag(v):
    return f"{v:g}".replace(".", "p").replace("-", "m")


def run_case(name, extra):
    log = HERE / "step2" / f"billow_cause_{name}_dp0.log"
    env = dict(os.environ, HYDRA_TAG=f"cause_{name}", HYDRA_SYMMETRY="1", HYDRA_CASADI_FALLBACK="1",
               HYDRA_MAX_ITER="300", **extra)
    t0, rmin, slow, status, last_it = time.time(), float("inf"), 0, "finished", -1
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([PY, str(HERE / "step2" / "run_billow.py"), "0", "0"], env=env,
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
        while p.poll() is None:
            time.sleep(5)
            text = log.read_text(encoding="utf-8", errors="replace")[-4000:].replace("\r", "\n")
            steps = STEP.findall(text)
            if steps:
                it, sec, res = int(steps[-1][0]), steps[-1][1], float(steps[-1][2])
                rmin = min(rmin, res) if it >= 5 else rmin
                if it != last_it:
                    slow = slow + 1 if sec and float(sec) > 60 else 0
                    last_it = it
                if it >= 10 and res > max(100 * rmin, 50):
                    status = f"diverged (res {res:.3g} N at it. {it}, min {rmin:.3g})"
                elif slow >= 3:
                    status = f"diverged (steps > 60 s at it. {it})"
            if time.time() - t0 > 25 * 60:
                status = "timeout (25 min)"
            if status != "finished":
                p.kill()
                break
    return status, time.time() - t0


if __name__ == "__main__":
    for fam in sys.argv[1:] or FAMILIES:
        for value, extra in FAMILIES[fam]:
            status, dt = run_case(f"{fam}_{tag(value)}", extra)
            print(f"{fam} {value:g}: {status}, {dt / 60:.1f} min", flush=True)
