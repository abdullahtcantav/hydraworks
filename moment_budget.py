"""Moment budget of the aero -> structure load transfer, about the KCU (2026-11-17).

    venv/Scripts/python.exe hydraworks/moment_budget.py

Replays one Hydra state (BUDGET_PATH, BUDGET_WIND, as trim_trace.py) through the Billow coupled loop with the sweep's
settings, captures every call of coupled_solver._map_aero_to_structure and, for the LAST one, splits the moment about
the KCU (struc node 0) into
    A  sum cp x F             the wing moment the trim balanced (VSM puts F at the panel's centre of pressure)
    B  sum p x f              the chordwise-distributed point loads on each AERO panel's chord line
    C  sum node x f_node      the loads the STRUCTURE receives (traction route)
A-B = chordwise placement, B-C = transfer; B-C is split per panel by linearity (one panel loaded at a time).
Also checks that the aero panels' LE/TE lie on the structure's canopy LE/TE (both are rotated to the trim attitude).
Writes step2/moment_budget<tag>.csv (per panel) and prints the totals.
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
from awetrim.aerostructural.coupled import aero2struc, coupled_solver  # noqa: E402
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = os.environ.get("KITE", "GENETRIX-HYDRA-14M-KCU12")
WIND = float(os.environ.get("BUDGET_WIND", "5.0"))
PATH_STEPS = [tuple(float(x) for x in s.split(":")) for s in os.environ.get("BUDGET_PATH", "1.90:0").split(",")]
MAX_ITER = int(os.environ.get("BUDGET_MAX_ITER", "60"))
TAG = os.environ.get("BUDGET_TAG", "")

calls = []
original_map = coupled_solver._map_aero_to_structure


def captured(config, f_aero, struc_nodes, results_aero, mapping, canopy_sections, strut_sections, panels,
             billow_structure, **kwargs):
    out = original_map(config, f_aero, struc_nodes, results_aero, mapping, canopy_sections, strut_sections,
                       panels, billow_structure, **kwargs)
    calls.append(dict(config=config, f_aero=np.array(f_aero, dtype=float), nodes=np.array(struc_nodes, dtype=float),
                      cps=np.array(results_aero["panel_cp_locations"], dtype=float), panels=panels,
                      canopy_sections=canopy_sections, strut_sections=strut_sections, mapping=mapping,
                      billow=billow_structure, out=out, opt_x=np.ravel(results_aero["opt_x"]).copy(),
                      alpha=np.degrees(np.ravel(results_aero.get("alpha_at_ac", np.nan)))))
    return out


coupled_solver._map_aero_to_structure = captured

fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
# PANELS=unchanged: VSM keeps the mapped structural sections (no spanwise re-meshing), as the traction assumes.
if os.environ.get("PANELS"):
    spec.setdefault("overrides", {}).setdefault("aerodynamics", {})["spanwise_panel_distribution"] = os.environ["PANELS"]
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=WIND)
prepared = rs.prepare(driver, case, spec, config)
for tape, steer in PATH_STEPS:
    config = rs._at(config, power_tape=0.0 if np.isnan(tape) else tape - prepared.power_tape_length, steering=steer)
    config["power_tape_extension_step"] = float(spec["depower"]["step"])
    config["steering_tape_extension_step"] = float(spec["steering"]["step"])
    config["aero_structural_solver"]["max_iter"] = MAX_ITER
    _, meta = driver.solve_step(case, prepared, config, final_state={})
    print(f"{tape:.2f}/{steer:+.3f} ->", meta.get("exit_reason"), meta.get("is_converged"), flush=True)

c = calls[-1]
f_nodes, dbg = c["out"]
ref = c["nodes"][0]                      # the KCU, the structure's fixed node
F, cps = c["f_aero"], c["cps"]
pts, fpts = np.asarray(dbg["points"]), np.asarray(dbg["forces"])
n_panels, n_chord = len(F), len(pts) // len(F)


def moment(points, forces):
    return np.cross(np.asarray(points) - ref, np.asarray(forces)).sum(axis=0)


A, B, C = moment(cps, F), moment(pts, fpts), moment(c["nodes"], f_nodes)
print(f"\nlast captured call: {len(calls)} calls, opt_x {np.round(c['opt_x'], 4)}")
print(f"|F| wing {np.linalg.norm(F.sum(0)):.1f} N, force error {np.linalg.norm(f_nodes.sum(0) - F.sum(0)):.2e} N")
for name, m in (("A trim (cp x F)", A), ("B chord points", B), ("C structure", C)):
    print(f"  {name:18s} [{m[0]:9.2f} {m[1]:9.2f} {m[2]:9.2f}] N m")
print(f"  A-B placement      {np.round(A - B, 2)}  |.| {np.linalg.norm(A - B):.2f}")
print(f"  B-C transfer       {np.round(B - C, 2)}  |.| {np.linalg.norm(B - C):.2f}")

# Do the aero panels sit on the structure? Nearest structural node to each panel's LE/TE midpoints.
nodes = c["nodes"]
gap = []
for p in c["panels"]:
    for q in (0.5 * (p.LE_point_1 + p.LE_point_2), 0.5 * (p.TE_point_1 + p.TE_point_2)):
        gap.append(np.min(np.linalg.norm(nodes - q, axis=1)))
gap = np.array(gap).reshape(-1, 2)
print(f"panel LE/TE mid -> nearest struc node [m]: LE median {np.median(gap[:, 0]):.3f} max {gap[:, 0].max():.3f}, "
      f"TE median {np.median(gap[:, 1]):.3f} max {gap[:, 1].max():.3f}")

# Per-panel transfer error by linearity: load one panel at a time through the same mapping.
rows = []
for k in range(n_panels):
    fk = np.zeros_like(F)
    fk[k] = F[k]
    nodal_k, dbg_k = original_map(c["config"], fk, c["nodes"], {"panel_cp_locations": c["cps"]}, c["mapping"],
                                  c["canopy_sections"], c["strut_sections"], c["panels"], c["billow"],
                                  is_with_conservation_check=False)
    sl = slice(k * n_chord, (k + 1) * n_chord)
    mb, mc = moment(pts[sl], fpts[sl]), moment(nodes, nodal_k)
    ma = np.cross(cps[k] - ref, F[k])
    # Effective point of application (perpendicular to F) of the chord-line loads and of the nodal loads, and the
    # shift between them in the panel's chord frame: chordwise (fraction of chord) and normal to chord (m).
    pk = c["panels"][k]
    le = 0.5 * (pk.LE_point_1 + pk.LE_point_2)
    chord_vec = 0.5 * (pk.TE_point_1 + pk.TE_point_2) - le
    chord_len = np.linalg.norm(chord_vec)
    e_c = chord_vec / chord_len
    e_s = (pk.LE_point_2 - pk.LE_point_1) / np.linalg.norm(pk.LE_point_2 - pk.LE_point_1)
    e_n = np.cross(e_c, e_s)
    e_n /= np.linalg.norm(e_n)
    f2 = F[k] @ F[k]
    r_b = np.cross(F[k], mb) / f2
    r_c = np.cross(F[k], mc) / f2
    d = r_c - r_b
    # Split the panel force into its chord-normal, chordwise and spanwise components and transfer each alone
    # (the mapping is linear in the force): a CAMBER OFFSET (load moved off the chord line along the normal)
    # shows up with the chordwise component, a CHORDWISE MISPLACEMENT with the normal one.
    split = {}
    for name, e in (("n", e_n), ("c", e_c), ("s", e_s)):
        f_comp = (F[k] @ e) * e
        fk_comp = np.zeros_like(F)
        fk_comp[k] = f_comp
        nodal_comp, _ = original_map(c["config"], fk_comp, c["nodes"], {"panel_cp_locations": c["cps"]},
                                     c["mapping"], c["canopy_sections"], c["strut_sections"], c["panels"],
                                     c["billow"], is_with_conservation_check=False)
        w_k = fpts[sl] @ F[k] / f2                      # the panel's chordwise weights
        mb_comp = moment(pts[sl], w_k[:, None] * f_comp[None, :])
        split[f"transfer_y_{name}"] = float((mb_comp - moment(nodes, nodal_comp))[1])
    rows.append(dict(**split, shift_chord_frac=float((d @ e_c) / chord_len), shift_normal_m=float(d @ e_n),
                     f_chordwise=float(F[k] @ e_c), f_normal=float(F[k] @ e_n), chord=float(chord_len),panel=k, alpha_deg=float(c["alpha"][k]) if c["alpha"].size == n_panels else np.nan,
                     F=float(np.linalg.norm(F[k])),
                     placement_y=float((ma - mb)[1]), transfer_x=float((mb - mc)[0]),
                     transfer_y=float((mb - mc)[1]), transfer_z=float((mb - mc)[2]),
                     transfer_norm=float(np.linalg.norm(mb - mc)),
                     le_gap=float(gap[k, 0]), te_gap=float(gap[k, 1])))
out = HERE / "step2" / f"moment_budget{TAG}.csv"
with open(out, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
    w.writeheader()
    w.writerows(rows)
tot = np.array([[r["transfer_x"], r["transfer_y"], r["transfer_z"]] for r in rows]).sum(0)
print(f"sum of per-panel transfer errors {np.round(tot, 2)} (should equal B-C)")
for name, label in (("n", "chord-normal force"), ("c", "chordwise force"), ("s", "spanwise force")):
    print(f"  pitch transfer error from the {label:18s}: {sum(r['transfer_y_' + name] for r in rows):8.2f} N m")
top = sorted(rows, key=lambda r: -r["transfer_norm"])[:10]
print("largest per-panel transfer errors:")
for r in top:
    print(f"  shift chord {r['shift_chord_frac']:+.4f} c, normal {r['shift_normal_m']:+.4f} m, f_c {r['f_chordwise']:+.1f} f_n {r['f_normal']:+.1f}")
    print(f"  panel {r['panel']:2d} alpha {r['alpha_deg']:6.1f} |F| {r['F']:7.1f} N  dM {r['transfer_norm']:7.2f} N m "
          f"(y {r['transfer_y']:7.2f})  LE gap {r['le_gap']:.3f} TE gap {r['te_gap']:.3f}")
print("wrote", out)

# Where do the canopy grid rows start and end relative to the AERO chord? The traction measures xi on the row's own
# first-to-last node; the aero side on its panel's LE-to-TE. Aero section m sits at s = m (rows - 1) / n_panels.
grid = np.asarray(c["billow"].fine_grid, dtype=int)
rows_n = grid.shape[0]
le_rows, te_rows = nodes[grid[:, 0]], nodes[grid[:, -1]]
print(f"\ncanopy grid {grid.shape}; aero panels {n_panels}")
print(" panel  s      LE offset along chord [c]  TE offset [c]   (canopy row end minus aero edge; + = aft)")
offs = []
for k, pk in enumerate(c["panels"]):
    s = (k + 0.5) * (rows_n - 1) / n_panels
    i0 = int(np.floor(s)); i1 = min(i0 + 1, rows_n - 1); t = s - i0
    le_row = (1 - t) * le_rows[i0] + t * le_rows[i1]
    te_row = (1 - t) * te_rows[i0] + t * te_rows[i1]
    le = 0.5 * (pk.LE_point_1 + pk.LE_point_2)
    te = 0.5 * (pk.TE_point_1 + pk.TE_point_2)
    cv = te - le
    L = np.linalg.norm(cv)
    offs.append(((le_row - le) @ cv / L**2, (te_row - te) @ cv / L**2))
    if k % 4 == 0 or k in (3, 4, 5, 6, 7):
        print(f"  {k:3d} {s:6.2f}   {offs[-1][0]:+.4f}                  {offs[-1][1]:+.4f}")
offs = np.array(offs)
print(f"median LE offset {np.median(offs[:, 0]):+.4f} c, TE offset {np.median(offs[:, 1]):+.4f} c")

# At the structural stations the canopy row ends should BE the aero section edges. Nearest aero LE/TE point per row:
aero_le = np.array([p.LE_point_1 for p in c["panels"]] + [c["panels"][-1].LE_point_2])
aero_te = np.array([p.TE_point_1 for p in c["panels"]] + [c["panels"][-1].TE_point_2])
d_le = np.array([np.min(np.linalg.norm(aero_le - q, axis=1)) for q in le_rows])
d_te = np.array([np.min(np.linalg.norm(aero_te - q, axis=1)) for q in te_rows])
print(f"row LE -> nearest aero LE [m]: median {np.median(d_le):.4f} max {d_le.max():.4f}; "
      f"row TE -> nearest aero TE: median {np.median(d_te):.4f} max {d_te.max():.4f}")
print("row LE/TE nodes:", grid[:4, 0], grid[:4, -1], " rows", rows_n)
# Is the aero mesh the structure rotated (or not) by the last trim attitude?
R = coupled_solver._rotation_from_euler_deg(c["opt_x"][1:4])
d_le_rot = np.array([np.min(np.linalg.norm(aero_le - R @ q, axis=1)) for q in le_rows])
d_le_inv = np.array([np.min(np.linalg.norm(aero_le - R.T @ q, axis=1)) for q in le_rows])
print(f"... if the rows are rotated by +attitude: median {np.median(d_le_rot):.4f}; by -attitude: {np.median(d_le_inv):.4f}")
