"""Step 5 with the EKF: the Hydra ROM's quasi-steady state against flight 27, EKF wind.

Same solve as qs_check_4tu.py (its QSSolver / run / summary), but the inputs come
from the EKF-AWE reconstruction (hydraworks/ekf/run_ekf_hydra.py):
the wind at the kite (speed and direction, per sample, smoothed) and the measured
kinematics stored with it (Trimble, ENU), rotated into the EKF's wind frame as the
V3 validator does (azimuth = atan2(y, x) - wind direction). The log law then only
shapes the wind along the tether (z0); at the kite it reproduces the EKF wind.

    python qs_check_ekf.py [--h5 ...] --scan --cycles 11-15
    python qs_check_ekf.py --tapes OUT IN --cycles 6-27 --phase out
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import load_4tu  # noqa: E402
import qs_check_4tu as Q  # noqa: E402
from awetrim.environment.profile_laws import friction_velocity  # noqa: E402
from awetrim.flight_data import load_flight  # noqa: E402

H5 = Q.ROOT / "results" / "GENETRIX-HYDRA-14M-KCU12" / "ekf" / "Genetrix Hydra 14m_2012-06-23.h5"
CYCLE_OFFSET = 1


def prepare_ekf(h5: Path, z0: float, smooth_s: float = 5.0) -> pd.DataFrame:
    f = load_flight(h5)
    e, m = f.ekf, f.measured
    t = e.time.to_numpy(float)
    dt0 = float(np.median(np.diff(t)))
    n = max(1, int(round(smooth_s / dt0)))
    wd = np.unwrap(e.wind_direction.to_numpy(float))
    wd = pd.Series(wd).rolling(n, center=True, min_periods=1).mean().to_numpy()
    vw = pd.Series(e.wind_speed_horizontal.to_numpy(float)).rolling(n, center=True, min_periods=1).mean().to_numpy()

    E, N, U = (m[f"kite_position_{k}"].to_numpy(float) for k in "xyz")
    vE, vN, vU = (m[f"kite_velocity_{k}"].to_numpy(float) for k in "xyz")
    c, s = np.cos(wd), np.sin(wd)
    x, y = E * c + N * s, -E * s + N * c
    vx, vy = vE * c + vN * s, -vE * s + vN * c
    pos, vel = np.c_[x, y, U], np.c_[vx, vy, vU]

    df = pd.DataFrame({"time": t})
    r = np.linalg.norm(pos, axis=1)
    phi, beta = np.arctan2(y, x), np.arcsin(np.clip(U / r, -1, 1))
    e_r = pos / r[:, None]
    e_phi = np.c_[-np.sin(phi), np.cos(phi), np.zeros_like(phi)]
    e_beta = np.c_[-np.sin(beta) * np.cos(phi), -np.sin(beta) * np.sin(phi), np.cos(beta)]
    v_phi, v_beta = np.sum(vel * e_phi, 1), np.sum(vel * e_beta, 1)
    df["distance_radial"], df["angle_elevation"], df["angle_azimuth"] = r, beta, phi
    df["angle_course"] = np.arctan2(v_phi, v_beta)
    df["speed_tangential"] = np.hypot(v_phi, v_beta)
    df["speed_radial_kite"] = np.sum(vel * e_r, 1)
    df["kite_height"] = U
    df["kite_vel_x"], df["kite_vel_y"], df["kite_vel_z"] = vx, vy, vU
    df["speed_radial"] = m.tether_reelout_speed.to_numpy(float)
    df["tension_tether_ground"] = m.ground_tether_force.to_numpy(float)
    df["rel_depower"] = m.kcu_actual_depower.to_numpy(float)
    df["rel_steering"] = m.kcu_actual_steering.to_numpy(float)
    df["speed_apparent_wind_meas"] = e.kite_apparent_windspeed.to_numpy(float)  # EKF's, not a sensor
    df["wind_speed_kite_ekf"] = vw
    df["tension_tether_kite_ekf"] = e.tether_force_kite.to_numpy(float)
    df["wing_lift_coefficient_ekf"] = e.wing_lift_coefficient.to_numpy(float)

    # phases / cycles exactly as load_4tu. The EKF record starts after the first
    # cycle of sect. 33 (its preprocessor drops samples below 50 m), so +1 keeps
    # the numbering of sect. 33 (checked on r range and reel-out tension per cycle).
    df = load_4tu.add_phases(df)
    df.loc[df.cycle >= 0, "cycle"] += CYCLE_OFFSET

    chi = np.unwrap(df.angle_course.to_numpy())
    rate = pd.Series(np.gradient(chi, t)).replace([np.inf, -np.inf], np.nan).interpolate(limit_direction="both")
    df["timeder_angle_course"] = gaussian_filter1d(rate.to_numpy(), sigma=max(1.0, 0.5 / dt0))
    df["speed_friction"] = friction_velocity(vw, np.maximum(U, 5.0), z0, xp=np)
    return df


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--h5", type=Path, default=H5)
    ap.add_argument("--tapes", nargs=2, type=float, default=(2.06, 2.25), metavar=("OUT", "IN"))
    ap.add_argument("--z0", type=float, default=0.0002)
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--cycles", default=None)
    ap.add_argument("--scan", action="store_true")
    ap.add_argument("--phase", choices=("out", "in", "both"), default="both")
    ap.add_argument("--out", type=Path, default=HERE / "out" / "ekf")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    df = prepare_ekf(a.h5, a.z0)
    anchors = Q.depower_anchors(df)
    step = max(1, int(round(a.dt / float(np.median(np.diff(df.time))))))
    df = df.iloc[::step]
    if a.cycles:
        lo, _, hi = a.cycles.partition("-")
        df = df[df.cycle.between(int(lo), int(hi or lo))]
    df = df[df.phase != ""] if a.phase == "both" else df[df.phase == a.phase]
    df = df.reset_index(drop=True)
    tag = f"ekf_z0{a.z0:g}"
    print(f"{len(df)} samples, cycles {df.cycle.min()}..{df.cycle.max()}, {tag}; "
          f"EKF wind at the kite p50 {df.wind_speed_kite_ekf.median():.1f} m/s")

    if a.scan:
        rows = []
        for tape in np.round(np.arange(1.75, 2.251, 0.05), 3):
            out = Q.run(df, np.full(len(df), tape), a.z0, label=f"tape {tape}")
            for ph in ("out", "in"):
                d = out[(out.phase == ph) & out.converged]
                if d.empty:
                    continue
                rows.append({"tape": tape, "phase": ph, "n": len(d),
                             "conv": np.mean(out[out.phase == ph].converged),
                             "T_err": np.nanmedian(d.tension_tether_ground_pred / d.tension_tether_ground_meas - 1),
                             "vtau_err": np.nanmedian(d.speed_tangential_pred / d.speed_tangential_meas - 1)})
            print(pd.DataFrame(rows).tail(2).to_string(index=False), flush=True)
        pd.DataFrame(rows).to_csv(a.out / f"scan_{tag}.csv", index=False)
    else:
        u_p = Q.depower_map(df, *a.tapes, anchors)
        print(f"depower map: rel_depower {anchors[0]:.1f} % -> {a.tapes[0]} m, {anchors[1]:.1f} % -> {a.tapes[1]} m")
        out = Q.run(df, u_p, a.z0)
        out["wind_speed_kite_ekf"] = df.wind_speed_kite_ekf.to_numpy()
        f = a.out / f"qs_{tag}_{a.tapes[0]:.2f}_{a.tapes[1]:.2f}.csv"
        out.to_csv(f, index=False)
        print(Q.summary(out))
        print("wrote", f)
