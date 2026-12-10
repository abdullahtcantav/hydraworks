"""Step-2 re-runs on the working Hydra model (KCU 12.2 m), so that the report's Chapter 5 uses one model.

    venv/Scripts/python.exe hydraworks/step2_kcu12/sweep.py GROUP [GROUP ...] [--jobs N] [--redo]

Each case runs run_case.py in its own process (OMP threads limited), with a watchdog (residual above 1e6 N, or 100x
its minimum after iteration 10 and above 50 N, or 40 min). One row per case is appended to summary.csv; finished
cases are skipped unless --redo. Variant kite folders (pressure, outer TE lines, flat plate) come from
make_variants.py.

Groups: see CASES below. Tip yaw: +y / -y tip section's chord y-component, deformed minus built, + = inboard
(compare_tip_yaw.chord_y; the built shape is the kite's aero_geometry.yaml).
"""
import csv
import json
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())


def chord_y(geo_path):
    """y-component of each section's chord direction (TE - LE), +y tip first (as ../compare_tip_yaw.py)."""
    import numpy as np
    import yaml
    raw = Path(geo_path).read_bytes()
    try:
        doc = yaml.safe_load(raw.decode("utf-8"))
    except UnicodeDecodeError:
        doc = yaml.safe_load(raw.decode("cp1252"))
    d = np.array(doc["wing_sections"]["data"], float)
    if d[0, 2] < 0:
        d = d[::-1]
    c = d[:, 4:7] - d[:, 1:4]
    return c[:, 1] / np.linalg.norm(c, axis=1)


PY = REPO / "venv" / "Scripts" / "python.exe"
KITE = "GENETRIX-HYDRA-14M-KCU12"
BUILT = chord_y(REPO / "data" / KITE / "aero_geometry.yaml")
STEP = re.compile(r"(\d+)/300 \[[^\]]*?res=([0-9.eE+-]+)N")
ROWS = {"converged": "Converged", "iterations": "Coupled iterations", "residual_N": "Final force residual",
        "wall_s": "Wall time", "T_N": "Tether force at kite", "alpha_deg": "Angle of attack",
        "v_a": "Apparent wind speed", "v_tau": "Tangential kite speed", "sideslip_deg": "Sideslip",
        "course_rate": "Course rate", "turn_radius_m": "Turn radius", "roll_deg": "Roll (attitude vs built shape)",
        "pitch_deg": "Pitch (attitude vs built shape)", "yaw_deg": "Yaw (attitude vs built shape)",
        "CL": "CL (VSM, deformed projected area)", "CD": "CD (VSM, deformed projected area)",
        "LD": "Lift-to-drag ratio (VSM force)", "slack": "Slack bridle lines",
        "def_max_m": "Wing deformation, max (rigid motion removed)",
        "depower_tape_m": "Depower tape length", "steer_half_m": "Steering half-difference"}
FIELDS = ["group", "name", "value", "status", "minutes", *ROWS, "tip_yaw_py", "tip_yaw_my", "spec"]
SUMMARY = HERE / "summary.csv"


def v(kite_suffix):
    return f"{KITE}-{kite_suffix}"


def tag(x):
    return f"{x:g}".replace(".", "p").replace("-", "m")


CASES = {
    # pilot: is 6 m/s usable for the steered / unsteered states with the Step-3 settings?
    "pilot": [("base_w6", 0, {}), ("st0p10_w6", 0.10, {"steering": 0.10}),
              ("base_w5", 0, {"wind": 5.0}), ("st0p10_w5", 0.10, {"wind": 5.0, "steering": 0.10})],
    # G25 check: is the Step-3 6 m/s plateau caused by the sweep's zero reel-out speed (higher load)?
    # Same states as Step 2 but v_r = 0, each started from the built shape; plus v_r 1.5 at +0.025 m.
    "vr_test": [("vr0_base", 0, {"v_r": 0.0}), ("vr0_st0p025", 0.025, {"v_r": 0.0, "steering": 0.025}),
                ("vr0_st0p05", 0.05, {"v_r": 0.0, "steering": 0.05}), ("vr0_dp0p2", 0.2, {"v_r": 0.0, "depower": 0.2}),
                ("vr1p5_st0p025", 0.025, {"steering": 0.025})],
    # the override path at factor 1 must reproduce base_w6
    "check": [("tube1", 1.0, {"billow": {"tube_stiffness_factor": 1.0}})],
    "depower": [(f"dp{tag(d)}", d, {"depower": d}) for d in (-0.20, -0.10, 0.10, 0.20)],
    "steering": [(f"st{tag(s)}", s, {"steering": s}) for s in (0.05, 0.20, -0.10)],
    "wind": [(f"wind{tag(w)}", w, {"wind": w}) for w in (2.0, 3.0, 4.5, 9.0)],
    "tube": [(f"tube{tag(f)}", f, {"billow": {"tube_stiffness_factor": f}}) for f in (0.5, 1.5, 2.0, 3.0, 4.0, 8.0)],
    "canopy": [(f"canopy{tag(f)}", f, {"billow": {"canopy_stiffness": f * 1.275e5}}) for f in (0.5, 2.0, 4.0)],
    "pressure": [(f"p{tag(p)}", p, {"kite": v(f"P{tag(p)}BAR")}) for p in (0.2, 0.3, 0.4, 0.7)],
    "pressure_nofix": [("p0p55_nofix", 0.55, {"billow": {"tube_fit_min_diameter": None}})],
    "br34": [(f"br34_{tag(d)}", d, {"kite": v(f"BR34{'P' if d >= 0 else 'M'}{round(abs(d) * 100):02d}")})
             for d in (-0.10, -0.05, 0.05, 0.10, 0.15, 0.20)],
    "br_single": [("br4_0p2", 0.20, {"kite": v("BR4P20")}), ("br3_0p2", 0.20, {"kite": v("BR3P20")})],
    "flatplate": [("flatplate", 1, {"kite": v("FLATPLATE")})],
    # KCU depth below the centre chord: the build_structure.py folders of ../sweep_kcu_depth.py (KCUSWEEP-12p2 is
    # the working model's structure; their as_config lacks only the tube stopgap, passed here)
    "kcudepth": [(f"kcu{tag(d)}", d, {"kite": f"GENETRIX-HYDRA-14M-KCUSWEEP-{tag(d)}",
                                      "billow": {"tube_fit_min_diameter": 0.1}})
                 for d in (8.0, 9.5, 11.0, 14.0, 17.0, 20.0, 25.0)],
    # G16 on the working model: forced symmetry on cases that cannot be symmetric
    "gravity_sym": [("grav_el0_sym", 0, {"gravity": True, "symmetry": True}),
                    ("grav_el30_sym", 30, {"gravity": True, "elevation": 30.0, "symmetry": True})],
    "gravity": [("grav_el0", 0, {"gravity": True}), ("grav_el30", 30, {"gravity": True, "elevation": 30.0}),
                ("nograv_el30", 30, {"elevation": 30.0})],
}


def done():
    if not SUMMARY.exists():
        return set()
    with open(SUMMARY, newline="", encoding="utf-8") as fh:
        return {r["name"] for r in csv.DictReader(fh)}


def parse(log_text):
    out = {}
    for key, label in ROWS.items():
        m = list(re.finditer(rf"^\s+{re.escape(label)}\s{{2,}}(\S+)", log_text, re.M))
        if m:
            out[key] = m[-1].group(1)
    return out


def run(group, name, value, spec):
    log = HERE / "logs" / f"{name}.log"
    log.parent.mkdir(exist_ok=True)
    env = dict(os.environ, OMP_NUM_THREADS="4", MKL_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    t0, rmin, status = time.time(), float("inf"), "finished"
    with open(log, "w", encoding="utf-8") as fh:
        p = subprocess.Popen([str(PY), str(HERE / "run_case.py"), name, json.dumps(spec)], env=env,
                             stdout=fh, stderr=subprocess.STDOUT, cwd=REPO)
        while p.poll() is None:
            time.sleep(10)
            steps = STEP.findall(log.read_text(encoding="utf-8", errors="replace")[-6000:].replace("\r", "\n"))
            if steps:
                it, res = int(steps[-1][0]), float(steps[-1][1])
                if it >= 5:
                    rmin = min(rmin, res)
                if res > 1e6 or (it >= 10 and res > max(100 * rmin, 50)):
                    status = f"diverged (res {res:.3g} N at it. {it})"
            if time.time() - t0 > 40 * 60:
                status = "timeout (40 min)"
            if status != "finished":
                p.kill()
                break
    text = log.read_text(encoding="utf-8", errors="replace").replace("\r", "\n")
    if status == "finished" and p.returncode not in (0, None):
        status = f"error (exit {p.returncode})"
    row = {"group": group, "name": name, "value": value, "status": status,
           "minutes": f"{(time.time() - t0) / 60:.1f}", "spec": json.dumps(spec), **parse(text)}
    geo = next((HERE / "runs" / name).glob("*/aero_geometry.yaml"), None)
    if geo is not None:
        y = chord_y(geo)
        row["tip_yaw_py"] = f"{-(y[0] - BUILT[0]):.3f}"
        row["tip_yaw_my"] = f"{y[-1] - BUILT[-1]:.3f}"
    write_header = not SUMMARY.exists()
    with open(SUMMARY, "a", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, FIELDS)
        if write_header:
            w.writeheader()
        w.writerow(row)
    print(f"{name}: {status}, conv {row.get('converged')}, it {row.get('iterations')}, T {row.get('T_N')}, "
          f"tip yaw {row.get('tip_yaw_py')} / {row.get('tip_yaw_my')}, {row['minutes']} min", flush=True)


if __name__ == "__main__":
    args = sys.argv[1:]
    jobs = int(args[args.index("--jobs") + 1]) if "--jobs" in args else 4
    redo = "--redo" in args
    groups = [a for a in args if a in CASES]
    skip = set() if redo else done()
    todo = [(g, *c) for g in groups for c in CASES[g] if c[0] not in skip]
    print(f"{len(todo)} cases, {jobs} in parallel", flush=True)
    with ThreadPoolExecutor(jobs) as ex:
        list(ex.map(lambda c: run(*c), todo))
