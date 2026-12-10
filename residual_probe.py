"""Which nodes carry the coupled residual on the 6 m/s plateau? (2026-11-17)

    venv/Scripts/python.exe hydraworks/residual_probe.py

Replays w6.0 steering 1.90 m +0.025 (identification.yaml settings) and records the loop's own f_residual (wrapping
coupled_solver.relative_residual_norm). Prints the largest nodal residuals of the last iteration, the nodes' names
and the segments attached to them.
"""
import copy, logging, os, sys, warnings
from pathlib import Path
import numpy as np, yaml
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
HERE = Path(__file__).resolve().parent; REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "examples" / "3_rom_identification"))
import run_identification_sweep as rs  # noqa: E402
from awetrim.aerostructural.coupled import coupled_solver  # noqa: E402
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = os.environ.get("KITE", "GENETRIX-HYDRA-14M-KCU12")
WIND = float(os.environ.get("PROBE_WIND", "6.0"))
TAPE, STEER = [float(x) for x in os.environ.get("PROBE_STATE", "1.90:0.025").split(":")]
rec = []
orig = coupled_solver.relative_residual_norm


def wrapped(f_residual, reference, *a, **k):
    rec.append(np.array(f_residual, dtype=float).reshape(-1, 3))
    return orig(f_residual, reference, *a, **k)


coupled_solver.relative_residual_norm = wrapped
fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=WIND)
prepared = rs.prepare(driver, case, spec, config)
config = rs._at(config, power_tape=TAPE - prepared.power_tape_length, steering=STEER)
config["power_tape_extension_step"] = float(spec["depower"]["step"])
config["steering_tape_extension_step"] = float(spec["steering"]["step"])
config["aero_structural_solver"]["max_iter"] = int(os.environ.get("PROBE_ITER", "30"))
_, meta = driver.solve_step(case, prepared, config, final_state={})
print("exit", meta.get("exit_reason"), "iterations", len(rec))
d = yaml.safe_load(open(REPO / "data" / KITE / "structure.yml", encoding="utf-8"))
names = [str(r[0]) for r in d["points"]["data"]]
H = d["segments"]["headers"]
segs = [dict(zip(H, r)) for r in d["segments"]["data"]]
for it in (len(rec) - 2, len(rec) - 1):
    r = rec[it]
    n = np.linalg.norm(r, axis=1)
    print(f"\niteration {it}: |residual| {np.linalg.norm(r):.3f} N, nodes > 1 N: {(n > 1).sum()}")
    for i in np.argsort(n)[::-1][:10]:
        nm = names[i] if i < len(names) else f"refined#{i}"
        attached = sorted({s["line"] for s in segs if nm in [str(p) for p in s["points"]]}) if i < len(names) else []
        print(f"  node {i:3d} ({nm:>6s}) {n[i]:7.3f} N {np.round(r[i], 2)}  lines {attached}")
np.save(HERE / "step2" / "residual_probe.npy", np.array(rec))
