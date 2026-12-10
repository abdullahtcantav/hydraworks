"""Read one flight of the Kitepower 2010-15 data set (4TU) in AWETrim's conventions.

Light step 5 on the Hydra (no EKF, Oriol 2026-11-18). Source: 4TU.ResearchData,
DOI 10.4121/uuid:5da7126d-e402-4872-87a9-58eaeb3b6b82 (FlightData.h5; or kitepowerdata.h5 or the
per-flight csv of csv_filtered.zip). Field definitions: report Appendix A.

The angles are NOT taken from the logged elevation / azimuth / course: they are
recomputed from pos_east / pos_north / height and the XSens NED velocity, in
AWETrim's wind frame (x downwind, z up, phi = atan2(y, x), chi = 0 towards the
zenith, chi = pi/2 towards +phi; utils/reference_frames.py). The logged angles
are kept with a ``_log`` suffix as a cross-check of the conventions.

    python load_4tu.py PATH [--flight DF_2012_06_23_1] [--out flight27.parquet]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_FLIGHT = "DF_2012_06_23_1"   # flight 27, Hydra, Maasvlakte II (the flight used in the report)

# system_state (report Tab. "SystemState")
SS_POWER, SS_REELOUT, SS_ZENITH, SS_DEPOWER, SS_INTERMEDIATE = 2, 3, 4, 5, 6


def read_raw(path: Path, flight: str = DEFAULT_FLIGHT) -> pd.DataFrame:
    """The flight's raw table, from a per-flight csv or from kitepowerdata.h5."""
    path = Path(path)
    if path.suffix.lower() == ".csv":
        return pd.read_csv(path)
    if path.suffix.lower() in (".h5", ".hdf5"):
        # pandas/PyTables "fixed" frames (blockN_items + blockN_values), read with
        # h5py so that PyTables is not needed. The file is the 4TU FlightData.h5
        # (all 2010-15 recordings); <flight>_EST adds the estimator's fields
        # (wind_speed_kite, wind_kite_east/north, mech_power, ...).
        import h5py
        with h5py.File(path, "r") as f:
            if flight not in f:
                raise KeyError(f"{flight} not in {path.name}; groups: {list(f.keys())}")
            g = f[flight]
            cols = {}
            for b in sorted(k for k in g.keys() if k.endswith("_items")):
                names = [s.decode() for s in g[b][:]]
                vals = g[b.replace("_items", "_values")][:]
                cols.update({n: vals[:, j] for j, n in enumerate(names)})
            return pd.DataFrame(cols)
    raise ValueError(f"unknown file type {path.suffix}")


def _wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def _as_rad(a):
    """Degrees -> rad when the values cannot be radians (|a| beyond 2 pi)."""
    return np.radians(a) if np.nanmax(np.abs(a)) > 2 * np.pi + 0.1 else a


def to_awetrim(raw: pd.DataFrame, wind_dir_col: str = "av_wind_dir",
               velocity: str = "trimble", smooth_pos_s: float = 0.5) -> pd.DataFrame:
    """Kinematics, controls and loads in AWETrim's names and frames, SI units."""
    # repeated time stamps (dt = 0) would break every derivative
    t_all = (raw["time_rel"] if "time_rel" in raw else raw["time"]).to_numpy(float)
    raw = raw[np.concatenate(([True], np.diff(t_all) > 1e-6))].reset_index(drop=True)
    df = pd.DataFrame()
    t = raw["time_rel"] if "time_rel" in raw else raw["time"] - raw["time"].iloc[0]
    df["time"] = t.to_numpy(float)

    # Upwind direction (compass, FROM), clockwise from north. Appendix A gives
    # av_wind_dir in rad, but FlightData.h5 stores both directions in DEGREES
    # and elevation / azimuth in RADIANS (flight 27: av_wind_dir 223-240,
    # elevation 0.24-1.35); units are therefore taken from the values.
    wd = _as_rad(raw[wind_dir_col].to_numpy(float))
    df["wind_dir_from"] = wd

    # Downwind unit vector in (east, north); AWETrim W: x downwind, y = z x x
    # (left looking downwind), z up.
    ex = np.stack([-np.sin(wd), -np.cos(wd)], axis=1)          # (E, N)
    ey = np.stack([-ex[:, 1], ex[:, 0]], axis=1)                # +90 deg CCW from above
    pe, pn, h = (raw[c].to_numpy(float) for c in ("pos_east", "pos_north", "height"))
    x = pe * ex[:, 0] + pn * ex[:, 1]
    y = pe * ey[:, 0] + pn * ey[:, 1]
    z = h
    # Velocity. pos_east / pos_north / height ARE the Trimble position (equal to
    # trimble_* where that is logged, gaps filled); the XSens unit is the
    # deficient one (report, flight #2; flight 27: its position is 83 m rms off
    # the Trimble's, its velocity correlates 0.3 with d(pos)/dt). Default: the
    # smoothed time derivative of the Trimble position.
    if velocity == "xsens":                     # vx north, vy east, vz down
        ve, vn, vu = raw["vy"].to_numpy(float), raw["vx"].to_numpy(float), -raw["vz"].to_numpy(float)
    else:
        from scipy.ndimage import gaussian_filter1d
        tt = df["time"].to_numpy()
        sig = max(1.0, smooth_pos_s / max(float(np.median(np.diff(tt))), 1e-3))
        ve, vn, vu = (np.gradient(gaussian_filter1d(c, sig), tt) for c in (
            raw["pos_east"].to_numpy(float), raw["pos_north"].to_numpy(float), raw["height"].to_numpy(float)))
    vxw = ve * ex[:, 0] + vn * ex[:, 1]
    vyw = ve * ey[:, 0] + vn * ey[:, 1]
    pos = np.stack([x, y, z], axis=1)
    vel = np.stack([vxw, vyw, vu], axis=1)

    r = np.linalg.norm(pos, axis=1)
    df["distance_radial"] = r
    df["angle_elevation"] = np.arcsin(np.clip(z / np.maximum(r, 1e-9), -1, 1))
    df["angle_azimuth"] = np.arctan2(y, x)
    e_r = pos / np.maximum(r, 1e-9)[:, None]
    phi, beta = df["angle_azimuth"].to_numpy(), df["angle_elevation"].to_numpy()
    e_phi = np.stack([-np.sin(phi), np.cos(phi), np.zeros_like(phi)], axis=1)
    e_beta = np.stack([-np.sin(beta) * np.cos(phi), -np.sin(beta) * np.sin(phi), np.cos(beta)], axis=1)
    v_rad = np.sum(vel * e_r, axis=1)
    v_phi = np.sum(vel * e_phi, axis=1)
    v_beta = np.sum(vel * e_beta, axis=1)
    df["speed_radial_kite"] = v_rad
    df["speed_tangential"] = np.hypot(v_phi, v_beta)
    df["angle_course"] = np.arctan2(v_phi, v_beta)           # chi = 0 up, pi/2 towards +phi
    df["kite_height"] = z
    df["kite_vel_x"], df["kite_vel_y"], df["kite_vel_z"] = vxw, vyw, vu

    # Winch and loads
    df["speed_radial"] = raw["v_reelout"].to_numpy(float)
    df["tension_tether_ground"] = raw["force"].to_numpy(float)
    df["tether_length"] = raw["tether_length_reelout"].to_numpy(float) if "tether_length_reelout" in raw \
        else raw["tetherLength"].to_numpy(float)
    df["kite_distance_log"] = raw["kite_distance"].to_numpy(float)

    # Wind and apparent wind
    df["wind_speed_6m"] = raw["wind_vel"].to_numpy(float)
    df["wind_speed_6m_avg"] = raw["av_wind_vel"].to_numpy(float)
    df["speed_apparent_wind_meas"] = raw["app_wind_kite"].to_numpy(float)

    # Controls and phases
    for c in ("rel_depower", "rel_steering", "depower", "steering", "set_depower", "set_steering",
              "system_state", "pod_ctrl_state"):
        if c in raw:
            df[c] = raw[c].to_numpy(float)

    # Estimator fields of the <flight>_EST group, when present
    if "wind_speed_kite" in raw:
        df["wind_speed_kite_est"] = raw["wind_speed_kite"].to_numpy(float)
    if "mech_power" in raw:
        df["mech_power_log"] = raw["mech_power"].to_numpy(float)

    # Logged angles, for the convention check only
    df["angle_elevation_log"] = _as_rad(raw["elevation"].to_numpy(float))
    df["angle_azimuth_log"] = _as_rad(raw["azimuth"].to_numpy(float))
    df["angle_course_log"] = raw["course"].to_numpy(float)
    return df


def add_wind_from_pitot(df: pd.DataFrame) -> pd.DataFrame:
    """Horizontal wind at the kite from the measured apparent-wind SPEED.

    Assumes the wind is horizontal along the averaged ground direction (x of the
    wind frame): |v_w e_x - v_k| = v_a,meas, the larger root. A one-sensor
    stand-in for the EKF's wind; NaN where it has no real root.
    """
    vk = df[["kite_vel_x", "kite_vel_y", "kite_vel_z"]].to_numpy()
    va = df["speed_apparent_wind_meas"].to_numpy()
    b = vk[:, 0]
    disc = b**2 - np.sum(vk**2, axis=1) + va**2
    vw = np.where(disc >= 0, b + np.sqrt(np.maximum(disc, 0)), np.nan)
    df["wind_speed_kite_pitot"] = vw
    return df


def add_phases(df: pd.DataFrame, v_min: float = 0.2) -> pd.DataFrame:
    """phase: 'out' (reel-out, ssPower/ssKiteReelOut-free), 'in' (reel-in), '' else; cycle ids.

    Reel-out = v_r > v_min outside the depower/zenith states; reel-in = v_r <
    -v_min. A cycle starts at each reel-out start following a reel-in.
    """
    vr = df["speed_radial"].to_numpy()
    ss = df["system_state"].to_numpy() if "system_state" in df else np.full(len(df), np.nan)
    out = (vr > v_min) & ~np.isin(ss, [SS_DEPOWER, SS_ZENITH])
    inn = vr < -v_min
    phase = np.where(out, "out", np.where(inn, "in", ""))
    df["phase"] = phase
    cyc = np.full(len(df), -1)
    c, last = -1, ""
    for i, p in enumerate(phase):
        if p == "out" and last == "in":
            c += 1
        if p:
            last = p
        cyc[i] = c
    df["cycle"] = cyc
    return df


def convention_report(df: pd.DataFrame) -> str:
    """Median |difference| of recomputed vs logged angles, both sign choices."""
    ok = np.isfinite(df["angle_azimuth_log"]) & (df["distance_radial"] > 50)
    d = df[ok]
    lines = []
    for name, ours, log in (
        ("elevation", d.angle_elevation, d.angle_elevation_log),
        ("azimuth", d.angle_azimuth, d.angle_azimuth_log),
        ("course", d.angle_course, d.angle_course_log),
    ):
        same = np.degrees(np.nanmedian(np.abs(_wrap(ours - log))))
        flip = np.degrees(np.nanmedian(np.abs(_wrap(ours + log))))
        lines.append(f"{name:9s}: median |ours - log| {same:6.2f} deg, |ours + log| {flip:6.2f} deg")
    vr = np.nanmedian(np.abs(d.speed_radial_kite - d.speed_radial))
    lines.append(f"radial   : median |v_r(kite) - v_reelout| {vr:.2f} m/s")
    rr = np.nanmedian(d.kite_distance_log - d.distance_radial)
    lines.append(f"distance : median kite_distance(log) - |pos| {rr:.2f} m")
    return "\n".join(lines)


def load(path, flight=DEFAULT_FLIGHT) -> pd.DataFrame:
    df = to_awetrim(read_raw(Path(path), flight))
    df = add_wind_from_pitot(df)
    return add_phases(df)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("path")
    ap.add_argument("--flight", default=DEFAULT_FLIGHT)
    ap.add_argument("--out", default=None, help="write the converted table (.csv or .parquet)")
    a = ap.parse_args()
    raw = read_raw(Path(a.path), a.flight)
    print(f"{len(raw)} rows, {raw.shape[1]} columns")
    print("columns:", ", ".join(map(str, raw.columns)))
    df = add_phases(add_wind_from_pitot(to_awetrim(raw)))
    print(f"time {df.time.iloc[0]:.0f}..{df.time.iloc[-1]:.0f} s, dt median {np.median(np.diff(df.time)):.3f} s")
    print(convention_report(df))
    n_c = df.cycle.max() + 1
    print(f"cycles: {n_c}; reel-out samples {np.sum(df.phase == 'out')}, reel-in {np.sum(df.phase == 'in')}")
    if a.out:
        out = Path(a.out)
        (df.to_parquet if out.suffix == ".parquet" else df.to_csv)(out, **({} if out.suffix == ".parquet" else {"index": False}))
        print("wrote", out)
