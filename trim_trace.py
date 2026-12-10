"""Trace the trim of every coupled iteration through the Hydra's 7-iteration cycle (step 3, 1.90 -> 1.85 m).

    venv/Scripts/python.exe hydraworks/trim_trace.py [max_iter]

Replays the first two anchors of chain w6.0_depower_1.75 as the sweep does (one structure, 1.90 m then
1.85 m), with aerodynamic_vsm.run_vsm_package wrapped: per call the guess handed in, the trim found, the
CasADi trim record, gamma convergence, AV stage, stalled panels, moment and the change of the aero mesh.
Writes step2/trim_trace.csv.
"""
import copy
import csv
import logging
import os
import sys
import warnings
from pathlib import Path

import numpy as np

warnings.filterwarnings("ignore")
logging.disable(logging.WARNING)
HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "examples" / "3_rom_identification"))
import run_identification_sweep as rs  # noqa: E402
from awetrim.aerostructural import aerodynamic_vsm  # noqa: E402
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = os.environ.get("KITE", "GENETRIX-HYDRA-14M-KCU12")
MAX_ITER = int(sys.argv[1]) if len(sys.argv) > 1 else 60
TUBE = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0   # structure.billow.tube_stiffness_factor
import os
AV = os.environ.get("TRACE_AV")          # aerodynamics artificial_viscosity_factor
WIND = float(os.environ.get("TRACE_WIND", "6.0"))
# TRACE_PATH="1.90:0,1.95:0,2.00:0,2.05:0" (power tape [m]:steering half difference [m]) replays another chain;
# TRACE_NAME tags the output files. Default: the 1.90 -> 1.85 m step of 2026-11-16.
PATH_STEPS = [tuple(float(x) for x in s.split(":")) for s in os.environ.get("TRACE_PATH", "1.90:0,1.85:0").split(",")]
NAME = os.environ.get("TRACE_NAME", "")
# TRACE_SEED=prev: hand each trim the previous call's converged circulation as gamma_seed (the branch lock
# experiment of 2026-11-17; the Billow coupled loop passes none, so every trim starts from a cold VSM solve).
SEED_PREV = os.environ.get("TRACE_SEED") == "prev"
TAG = ("" if TUBE == 1.0 else f"_tube{TUBE:g}") + (f"_av{AV}" if AV else "") + ("" if WIND == 6.0 else f"_w{WIND:g}") + (f"_{NAME}" if NAME else "") + ("_seedprev" if os.environ.get("TRACE_SEED") == "prev" else "")
rows, state, arrays = [], {"le": None, "phase": ""}, {"gamma": [], "alpha": [], "cl": [], "phase": []}
original = aerodynamic_vsm.run_vsm_package


def traced(*args, **kwargs):
    seeded = SEED_PREV and state.get("gamma") is not None and kwargs.get("gamma_seed") is None
    if seeded:
        kwargs["gamma_seed"] = state["gamma"]
    out = original(*args, **kwargs)
    res = out[2]
    if SEED_PREV and res.get("converged"):
        state["gamma"] = np.ravel(np.asarray(res["gamma_distribution"], dtype=float)).copy()
    le = np.asarray(kwargs.get("le_arr"), dtype=float)
    d_le = np.nan if state["le"] is None else float(np.abs(le - state["le"]).max())
    state["le"] = le.copy()
    ct = res.get("casadi_trim") or {}
    guess = kwargs.get("current_guess")
    rows.append({
        "phase": state["phase"], "call": len(rows), "seeded": seeded,
        "guess_v": None if guess is None else float(guess[0]),
        "v_tau": float(res["opt_x"][0]), "roll": float(res["opt_x"][1]), "pitch": float(res["opt_x"][2]),
        "yaw": float(res["opt_x"][3]), "chi_dot": float(res["opt_x"][4]),
        "converged": res.get("converged"), "gamma_converged": res.get("gamma_converged"),
        "av_stage": res.get("av_stage"), "attached_pred": res.get("attached_predictor_converged"),
        "n_stalled": res.get("n_stalled_panels"), "alpha": res.get("aoa_deg"),
        "moment_y": float(np.ravel(res.get("moment_total_nm", [np.nan] * 3))[1]) if res.get("moment_total_nm") is not None else np.nan,
        "trim_res": aerodynamic_vsm.casadi_trim_residual(res),
        "casadi": str({k: ct.get(k) for k in ("passes", "converged", "iterations", "residual", "fallback") if isinstance(ct, dict)})[:160],
        "max_d_le_m": d_le,
    })
    arrays["gamma"].append(np.ravel(np.asarray(res.get("gamma_distribution"), dtype=float)))
    arrays["alpha"].append(np.ravel(np.asarray(res.get("alpha_array"), dtype=float)))
    arrays["cl"].append(np.ravel(np.asarray(res.get("cl_distribution"), dtype=float)))
    arrays["phase"].append(state["phase"])
    return out


aerodynamic_vsm.run_vsm_package = traced
fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=WIND)
if AV:   # the CasADi trim and the gamma loop read it from the VSM solver object
    case.vsm_solver.artificial_viscosity_factor = float(AV)
    config["aerodynamic"]["artificial_viscosity_factor"] = float(AV)
config.setdefault("structural_billow", {})["tube_stiffness_factor"] = TUBE
prepared = rs.prepare(driver, case, spec, config)
for tape, steer in PATH_STEPS:
    phase = f"{tape:.2f}/{steer:+.3f}"
    state["phase"] = phase
    config = rs._at(config, power_tape=tape - prepared.power_tape_length, steering=steer)
    config["power_tape_extension_step"] = float(spec["depower"]["step"])
    config["steering_tape_extension_step"] = float(spec["steering"]["step"])
    config["aero_structural_solver"]["max_iter"] = MAX_ITER
    _, meta = driver.solve_step(case, prepared, config, final_state={})
    print(phase, "->", meta.get("exit_reason"), meta.get("is_converged"), flush=True)
with open(HERE / "step2" / f"trim_trace{TAG}.csv", "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
np.savez(HERE / "step2" / f"trim_trace_arrays{TAG}.npz", **{k: np.array(v) for k, v in arrays.items()})
print("wrote", HERE / "step2" / f"trim_trace{TAG}.csv", len(rows), "calls")
