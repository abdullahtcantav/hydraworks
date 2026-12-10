"""Experiment (2026-11-17): a pitch-moment-consistent load transfer, does the rigid pitch flicker go away?

    MFIX=1 MFIX_PATH="1.90:0.025,1.90:0.05,..." MFIX_WIND=5.0 venv/Scripts/python.exe hydraworks/moment_fix_trace.py

moment_budget.py measured that the traction route hands the structure ~94 N m more nose-down pitch (about the KCU)
than the trim balanced: each panel's load lands 1-7 % of the chord aft of where VSM puts it. The structure, pinned at
the KCU only, sheds that by swinging, and the swing flickers.

With MFIX=1 every coupled_solver._map_aero_to_structure call shifts ALL panels' centres of pressure along their chords
by one delta [fraction of chord], chosen by secant so that the structure's pitch moment about the KCU equals the trim's
(sum cp x F). Not a fix proposal yet: a test of the cause. src/ is untouched.
Settle tolerance is reset to MFIX_RTOL (default 1e-4, the as_config value) to see the flicker as production would.
Writes step2/mfix_trace<tag>.csv.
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
if os.environ.get("MFIX_LOG"):
    logging.disable(logging.NOTSET)
    logging.basicConfig(level=logging.INFO)
HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "examples" / "3_rom_identification"))
import run_identification_sweep as rs  # noqa: E402
from awetrim.aerostructural.coupled import coupled_solver  # noqa: E402
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = os.environ.get("KITE", "GENETRIX-HYDRA-14M-KCU12")
FIX = os.environ.get("MFIX", "1") == "1"
WIND = float(os.environ.get("MFIX_WIND", "5.0"))
PATH_STEPS = [tuple(float(x) for x in s.split(":")) for s in os.environ.get("MFIX_PATH", "1.90:0").split(",")]
MAX_ITER = int(os.environ.get("MFIX_MAX_ITER", "300"))
RTOL = float(os.environ.get("MFIX_RTOL", "1e-4"))
# shift: one chordwise CP shift (pitch only); couple: 3-axis couple; sync: rotate Billow's state with the trim
MODE = os.environ.get("MFIX_MODE", "shift")
MODES = set(MODE.split("+"))
TAG = os.environ.get("MFIX_TAG", "") + (f"_fix_{MODE.replace('+', '_')}" if FIX else "_nofix")

rows, state = [], {"phase": "", "delta": 0.0}
original_map = coupled_solver._map_aero_to_structure


def _pitch(points, forces, ref):
    return float(np.cross(np.asarray(points) - ref, np.asarray(forces)).sum(axis=0)[1])


def fixed(config, f_aero, struc_nodes, results_aero, mapping, canopy_sections, strut_sections, panels,
          billow_structure, **kwargs):
    nodes = np.asarray(struc_nodes, dtype=float)
    ref = nodes[0]
    F = np.asarray(f_aero, dtype=float)
    cps = np.asarray(results_aero["panel_cp_locations"], dtype=float)
    target = _pitch(cps, F, ref)
    chords = np.array([0.5 * (p.TE_point_1 + p.TE_point_2) - 0.5 * (p.LE_point_1 + p.LE_point_2) for p in panels])

    def mapped(delta):
        ra = dict(results_aero)
        ra["panel_cp_locations"] = cps + delta * chords
        out = original_map(config, F, struc_nodes, ra, mapping, canopy_sections, strut_sections, panels,
                           billow_structure, **kwargs)
        return out, _pitch(nodes, out[0], ref) - target

    if FIX and "sync" in MODES and billow_structure is not None:
        # The loop has just rotated its copy of the nodes by the trim's attitude increment (rotate_geometry), but
        # Billow's state still holds the unrotated positions and frames, and the relaxation sync later replaces the
        # positions only. Rotate Billow's positions AND frames by the same R, so a rigid rotation stays rigid.
        import dataclasses
        R = coupled_solver._rotation_from_euler_deg(np.ravel(results_aero["opt_x"])[1:4])
        st = billow_structure.state
        frames = np.asarray(st.frames, dtype=float)
        rotated = np.einsum("ij,njk->nik", R, frames.reshape(-1, 3, 3)).reshape(frames.shape)
        billow_structure.state = dataclasses.replace(st, positions=nodes.copy(), frames=rotated)
        state["n_sync"] = state.get("n_sync", 0) + 1
    out0, err0 = mapped(0.0)
    delta, out, err, n_maps = 0.0, out0, err0, 1
    if FIX and "couple" in MODES:
        # Zero-net-force couple on the loaded canopy nodes, f_i = w_i omega x (r_i - c), weights = the nodes' share
        # of the load, c their weighted centroid; J omega = dM with J the weighted second-moment tensor.
        f_nodes = np.array(out0[0], dtype=float)
        target_vec = np.cross(cps - ref, F).sum(axis=0)
        d_m = target_vec - np.cross(nodes - ref, f_nodes).sum(axis=0)
        w = np.linalg.norm(f_nodes, axis=1)
        loaded = w > 0
        w = w / w.sum()
        cen = (w[:, None] * nodes).sum(axis=0)
        r = nodes - cen
        J = np.zeros((3, 3))
        for i in np.flatnonzero(loaded):
            J += w[i] * ((r[i] @ r[i]) * np.eye(3) - np.outer(r[i], r[i]))
        omega = np.linalg.solve(J, d_m)
        f_corr = w[:, None] * np.cross(omega, r)
        f_nodes = f_nodes + f_corr
        resid = target_vec - np.cross(nodes - ref, f_nodes).sum(axis=0)
        rows.append({"phase": state["phase"], "call": len(rows), "target_My": float(target_vec[1]),
                     "err_My_unfixed": err0, "err_My": float(resid[1]), "delta_c": float(np.linalg.norm(d_m)),
                     "n_maps": 1, "opt_pitch": float(np.ravel(results_aero["opt_x"])[2]),
                     "v_tau": float(np.ravel(results_aero["opt_x"])[0]),
                     "dMx": float(d_m[0]), "dMz": float(d_m[2]), "corr_force_max": float(np.abs(f_corr).max())})
        return (f_nodes, out0[1]) if isinstance(out0, tuple) else f_nodes
    if FIX and "shift" in MODES:
        d_prev, e_prev = 0.0, err0
        d = state["delta"] if state["delta"] != 0.0 else -0.01
        for _ in range(6):
            out, err = mapped(d)
            n_maps += 1
            if abs(err) < 0.05 or d == d_prev:
                break
            d_new = d - err * (d - d_prev) / (err - e_prev)
            d_prev, e_prev, d = d, err, float(np.clip(d_new, -0.15, 0.15))
        delta = d
        state["delta"] = delta
    rows.append({"phase": state["phase"], "call": len(rows), "target_My": target, "err_My_unfixed": err0,
                 "err_My": err, "delta_c": delta, "n_maps": n_maps,
                 "opt_pitch": float(np.ravel(results_aero["opt_x"])[2]), "v_tau": float(np.ravel(results_aero["opt_x"])[0]),
                 "dMx": np.nan, "dMz": np.nan, "corr_force_max": np.nan})
    return out


coupled_solver._map_aero_to_structure = fixed

fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
# PANELS=unchanged: VSM keeps the mapped structural sections (no spanwise re-meshing), as the traction assumes.
if os.environ.get("PANELS"):
    spec.setdefault("overrides", {}).setdefault("aerodynamics", {})["spanwise_panel_distribution"] = os.environ["PANELS"]
# MFIX_SPEC="structure.billow.canopy_wrinkling=false": as_config-block overrides applied BEFORE the model is built.
for item in filter(None, os.environ.get("MFIX_SPEC", "").split(",")):
    key, value = item.split("=")
    *path, name = key.split(".")
    node = spec.setdefault("overrides", {})
    for part in path:
        node = node.setdefault(part, {})
    node[name] = {"true": True, "false": False}.get(value.lower(), None)
    if node[name] is None:
        node[name] = float(value)
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=WIND)
config["aero_structural_solver"]["force_settle_rtol"] = RTOL
prepared = rs.prepare(driver, case, spec, config)
for tape, steer in PATH_STEPS:
    state["phase"] = f"{tape:.2f}/{steer:+.3f}"
    config = rs._at(config, power_tape=tape - prepared.power_tape_length, steering=steer)
    config["power_tape_extension_step"] = float(spec["depower"]["step"])
    config["steering_tape_extension_step"] = float(spec["steering"]["step"])
    config["aero_structural_solver"]["max_iter"] = MAX_ITER
    config["aero_structural_solver"]["force_settle_rtol"] = RTOL
    # MFIX_SET="aero_structural_solver.is_with_aitken_relaxation=false,aero_structural_solver.relaxation_factor=0.3"
    for item in filter(None, os.environ.get("MFIX_SET", "").split(",")):
        key, value = item.split("=")
        block, name = key.split(".")
        config[block][name] = {"true": True, "false": False}.get(value.lower(), None)
        if config[block][name] is None:
            config[block][name] = float(value)
    _, meta = driver.solve_step(case, prepared, config, final_state={})
    n = sum(r["phase"] == state["phase"] for r in rows)
    print(f"{state['phase']} -> {meta.get('exit_reason')} converged={meta.get('converged')} calls={n}", flush=True)
    if not meta.get("converged"):
        break
out = HERE / "step2" / f"mfix_trace{TAG}.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
print("wrote", out)
