"""How much pitching moment does VSM's centre-of-pressure clamp withhold from the structure?

    venv/Scripts/python.exe hydraworks/cp_clamp_check.py [KITE] [power_tape_extension_m]

Solves one centre-window state as the step-3 sweep does (Billow, sweep config of the kite's
identification.yaml, 6 m/s), takes the final trimmed VSM result and, per panel, repeats
BodyAerodynamics.compute_center_of_pressure: lever = m_pitch / F_perp along the chord, clamped to
[-0.25 c, 0.75 c]. Prints the panels whose lever is clamped and the pitching moment that the clamp
removes (moment the trim balances but aero2struc cannot place on the chord).
"""
import copy
import logging
import pickle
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
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = sys.argv[1] if len(sys.argv) > 1 else "GENETRIX-HYDRA-14M-KCU12"
TAPE = float(sys.argv[2]) if len(sys.argv) > 2 else 0.0

fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=6.0, power_tape=TAPE, steering=0.0)
config["power_tape_extension_step"] = float(spec["depower"]["step"])
config["steering_tape_extension_step"] = float(spec["steering"]["step"])
prepared = rs.prepare(driver, case, spec, config)
final_state: dict = {}
_, meta = driver.solve_step(case, prepared, config, final_state=final_state)
res, body = final_state["results_aero"], final_state["body_aero"]
print("results_aero keys:", sorted(k for k in res if isinstance(k, str))[:60])
with open(HERE / "step2" / f"cp_clamp_state_{KITE}_{TAPE:+.3f}.pkl", "wb") as fh:
    pickle.dump({k: v for k, v in res.items() if isinstance(v, (np.ndarray, list, float, int, str))}, fh)

F = np.asarray(res["F_distribution"], dtype=float)
M = res.get("M_distribution")
ref = np.asarray(config["aerodynamic"]["reference_point"], dtype=float)
if M is None:
    print("no M_distribution in the trim result; stopping here")
    sys.exit(0)
M = np.asarray(M, dtype=float)
rows, lost = [], np.zeros(3)
for i, panel in enumerate(body.panels):
    ac, y, z, c = panel.aerodynamic_center, panel.y_airf, panel.z_airf, panel.chord
    m_local = M[i] - np.cross(ac - ref, F[i])
    m_pitch = float(m_local @ z)
    f_perp = float(np.cross(y, F[i]) @ z)
    lever = m_pitch / f_perp if abs(f_perp) > 1e-12 else np.inf
    clamped = float(np.clip(lever, -0.25 * c, 0.75 * c))
    missing = (lever - clamped) * f_perp if np.isfinite(lever) else m_pitch
    lost += missing * z
    rows.append((i, np.linalg.norm(F[i]), f_perp, m_pitch, lever / c, clamped / c, missing))
print(f"\n{KITE}, tape {TAPE:+.3f} m: {len(rows)} panels, |F| total {np.linalg.norm(F.sum(0)):.0f} N")
print(" i   |F|[N]  F_perp[N]  m_pitch[Nm]  lever/c  clamped/c  missing[Nm]")
for r in rows:
    if abs(r[6]) > 1e-6 or r[0] < 6 or r[0] > len(rows) - 7:
        print(f"{r[0]:2d} {r[1]:8.1f} {r[2]:9.2f} {r[3]:11.3f} {r[4]:8.3f} {r[5]:9.3f} {r[6]:11.3f}")
n_clamped = sum(abs(r[6]) > 1e-6 for r in rows)
print(f"clamped panels: {n_clamped}; moment withheld from the structure (vector sum): {lost.round(2)} N m, "
      f"|.| {np.linalg.norm(lost):.2f} N m; sum |missing| {sum(abs(r[6]) for r in rows):.2f} N m")
