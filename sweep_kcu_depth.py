"""KCU-distance (bridle length) sweep of the Hydra: build, convert, run Billow dp 0, with a watchdog.

For each depth d [m] below the centre chord:
  build_structure.py (HYDRA_BRIDLE_HEIGHT=d) -> v1.0.0 converter -> data/GENETRIX-HYDRA-14M-KCUSWEEP-<d>/
  (git-excluded; other files copied from the Hydra folder, system.yaml synced)
  step2/run_billow.py 0 0 (forced symmetry, casadi_fallback, max_iter 300) -> step2/billow_kcusweep_<d>/
The watchdog kills a run whose residual exceeds 100 x its minimum (and 50 N) after iteration 10, whose
step takes > 60 s three times running, or that runs > 25 min, and records it as diverged.

    venv/Scripts/python.exe hydraworks/sweep_kcu_depth.py 8 9.5 11 12.2 14 17 20 25
"""
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
PY = str(REPO / "venv" / "Scripts" / "python.exe")
SRC = REPO / "data" / "GENETRIX-HYDRA-14M"
V100 = REPO.parent / "AWETrim-v100" / "src"
STEP = re.compile(r"(\d+)/\d+ \[[^,\]]*(?:,\s*([\d.]+)s/it)?[^\]]*res=([\d.eE+-]+)N")


def tag(d):
    return f"{d:g}".replace(".", "p")


def build(d):
    kite = f"GENETRIX-HYDRA-14M-KCUSWEEP-{tag(d)}"
    dst = REPO / "data" / kite
    dst.mkdir(exist_ok=True)
    for f in ("aero_geometry.yaml", "as_config.yaml", "system.yaml"):
        shutil.copy(SRC / f, dst / f)
    if not (dst / "2D_polars_masure").exists():
        shutil.copytree(SRC / "2D_polars_masure", dst / "2D_polars_masure")
    fem = HERE / f"hydra_struc_geometry_FEM_full_kcusweep_{tag(d)}.yaml"
    env = dict(os.environ, HYDRA_BRIDLE_HEIGHT=str(d), HYDRA_STRUCT_OUT=str(fem))
    subprocess.run([PY, str(HERE / "build_structure.py")], env=env, check=True, capture_output=True)
    env = dict(os.environ, PYTHONPATH=str(V100))
    subprocess.run([PY, "-m", "awetrim.aerostructural.coupled.awesio_structure", str(fem),
                    str(dst / "structure.yml"), "--name", "GENETRIX-HYDRA-14M"],
                   env=env, check=True, capture_output=True, cwd=REPO)
    subprocess.run([PY, "-c", "from awetrim.utils.system_yml_sync import update_from_geometry as u;"
                    f"u(r'{dst / 'system.yaml'}', r'{dst / 'structure.yml'}')"],
                   check=True, capture_output=True, cwd=REPO)
    return kite


def run(d, kite):
    log = HERE / "step2" / f"billow_kcusweep_{tag(d)}_dp0.log"
    env = dict(os.environ, HYDRA_KITE=kite, HYDRA_TAG=f"kcusweep_{tag(d)}", HYDRA_SYMMETRY="1",
               HYDRA_CASADI_FALLBACK="1", HYDRA_MAX_ITER="300")
    t0, rmin, slow, status = time.time(), float("inf"), 0, "finished"
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([PY, str(HERE / "step2" / "run_billow.py"), "0", "0"], env=env,
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
        last_it = -1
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
    for d in map(float, sys.argv[1:]):
        kite = build(d)
        status, dt = run(d, kite)
        print(f"KCU {d:g} m: {status}, {dt / 60:.1f} min", flush=True)
