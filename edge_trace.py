"""Where do the aero panel edges drift away from the structure's LE/TE nodes? (2026-11-17)

    KITE=... venv/Scripts/python.exe hydraworks/edge_trace.py

Replays the 5 m/s built-tape state for a few coupled iterations and, per iteration, compares
  (1) le_arr handed to run_vsm_package       vs the structure's LE nodes before the rotation,
  (2) the trimmed body's panel LE points       vs that le_arr,
  (3) the panel LE points                      vs the structure's LE nodes after rotate_geometry.
"""
import copy, logging, os, sys, warnings
from pathlib import Path
import numpy as np
warnings.filterwarnings("ignore"); logging.disable(logging.WARNING)
HERE = Path(__file__).resolve().parent; REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "examples" / "3_rom_identification"))
import run_identification_sweep as rs  # noqa: E402
from awetrim.aerostructural import aerodynamic_vsm  # noqa: E402
from awetrim.aerostructural.coupled import coupled_solver  # noqa: E402
from awetrim.identification import aerostructural_dataset as ds  # noqa: E402

KITE = os.environ.get("KITE", "GENETRIX-HYDRA-14M-KCU12")
WIND = float(os.environ.get("EDGE_WIND", "5.0"))
st = {}
orig_vsm, orig_map = aerodynamic_vsm.run_vsm_package, coupled_solver._map_aero_to_structure


def vsm(*a, **k):
    st["le_arr"] = np.array(k["le_arr"], dtype=float); st["te_arr"] = np.array(k["te_arr"], dtype=float)
    return orig_vsm(*a, **k)


def mp(config, f, nodes, res, mapping, cs, ss, panels, billow, **kw):
    nodes = np.asarray(nodes, dtype=float)
    grid = np.asarray(billow.fine_grid, dtype=int)
    le_rows = nodes[grid[:, 0]]
    ple = np.array([p.LE_point_1 for p in panels] + [panels[-1].LE_point_2])
    n_per = (len(ple) - 1) // (len(le_rows) - 1)
    sec = ple[::n_per]                                   # aero sections at the structural stations
    le_arr_st = st["le_arr"][::n_per] if len(st["le_arr"]) == len(ple) else st["le_arr"]
    R = coupled_solver._rotation_from_euler_deg(np.ravel(res["opt_x"])[1:4])
    unrot = (R.T @ le_rows.T).T                          # the structure's LE nodes before rotate_geometry
    print(f"it {st.setdefault('i', 0):3d} att {np.round(np.ravel(res['opt_x'])[1:4], 4)} | "
          f"(1) le_arr-struct(pre) {np.abs(le_arr_st - unrot).max():.4f} "
          f"(2) panels-le_arr {np.abs(sec - le_arr_st).max():.4f} "
          f"(3) panels-struct(post) {np.abs(sec - le_rows).max():.4f} m | "
          f"panels-R@le_arr {np.abs(sec - (R @ le_arr_st.T).T).max():.4f}", flush=True)
    if st["i"] == int(os.environ.get("EDGE_ITER", "8")) - 1:
        ordered = np.linalg.norm(sec - (R @ le_arr_st.T).T, axis=1)
        nearest = np.array([np.min(np.linalg.norm(ple - R @ q, axis=1)) for q in le_arr_st])
        print("per station |panel section LE - R le_arr| [m], same index:", np.round(ordered, 3))
        print("per station nearest panel LE point [m]:", np.round(nearest, 3))
        te_sec = np.array([p.TE_point_1 for p in panels] + [panels[-1].TE_point_2])[::n_per]
        te_st = st["te_arr"][::n_per]
        print("per station |panel section TE - R te_arr|:", np.round(np.linalg.norm(te_sec - (R @ te_st.T).T, axis=1), 3))
        print("le_arr y:", np.round(le_arr_st[:, 1], 2)); print("panel sec y:", np.round(sec[:, 1], 2))
    st["i"] += 1
    return orig_map(config, f, nodes, res, mapping, cs, ss, panels, billow, **kw)


aerodynamic_vsm.run_vsm_package = vsm
coupled_solver._map_aero_to_structure = mp
fid, spec = ds.identification_settings(REPO / "data" / KITE / "identification.yaml", "sweep", "billow")
driver, case = rs.open_case(fid, spec, KITE)
config = rs._at(copy.deepcopy(case.config), wind_speed=WIND)
prepared = rs.prepare(driver, case, spec, config)
config = rs._at(config, power_tape=0.0, steering=0.0)
config["aero_structural_solver"]["max_iter"] = int(os.environ.get("EDGE_ITER", "8"))
driver.solve_step(case, prepared, config, final_state={})
