"""Hydra 2012 (Kitepower 2010-15 data set, FlightData.h5) -> EKF-AWE processed flight data.

Written for the Hydra pilot in AWETrim (hydraworks/ekf/, NOTES sect. 34).
Source: Schmehl, van der Vlugt, Fechner (2020), 4TU.ResearchData,
doi:10.4121/uuid:5da7126d-e402-4872-87a9-58eaeb3b6b82; one pandas/PyTables
fixed frame per recording, read with h5py. The <flight>_EST group is used: it
carries the Trimble position next to the raw fields.

Facts about the file that differ from the report's Appendix A (sect. 33):
elevation / azimuth in rad, wind directions in deg, app_wind_kite all NaN on
flight 27, the XSens velocity unusable (velocity and acceleration are therefore
derivatives of the Trimble position pos_east / pos_north / height), repeated
time stamps.

Output: processed_data/flight_data/<model>/<model>_<date>.csv in ENU, resampled
to RESAMPLE_HZ (the shared tuning's per-step random walks are 10 Hz values).
"""

import os
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

H5_NAME = "FlightData.h5"
GROUPS = {"2012-06-23": "DF_2012_06_23_1_EST"}   # flight 27
RESAMPLE_HZ = 10.0
MIN_HEIGHT = 50.0        # flying (as process_v3_data.py)
SMOOTH_POS_S = 0.5       # Gaussian sigma on the position before differentiating
SMOOTH_VEL_S = 0.5       # and on the velocity before the acceleration


def read_group(path, group):
    with h5py.File(path, "r") as f:
        g = f[group]
        cols = {}
        for b in sorted(k for k in g.keys() if k.endswith("_items")):
            names = [s.decode() for s in g[b][:]]
            vals = g[b.replace("_items", "_values")][:]
            cols.update({n: vals[:, j] for j, n in enumerate(names)})
    return pd.DataFrame(cols)


def _rad(a):
    a = np.asarray(a, float)
    return np.radians(a) if np.nanmax(np.abs(a)) > 2 * np.pi + 0.1 else a


def phase_index(v_r, state, v_min=0.2):
    """EKF-AWE / AWETrim phase ids: 1 reel-out, 2 out->in, 3 reel-in, 4 in->out."""
    out = (v_r > v_min) & ~np.isin(state, [4, 5])   # not ssWaitUntilPointedAtZenith / ssDepower
    inn = v_r < -v_min
    idx = np.zeros(len(v_r), dtype=int)
    idx[out], idx[inn] = 1, 3
    last = 0
    for i in range(len(idx)):              # transitions take the id of the change they lead to
        if idx[i] == 0 and last:
            idx[i] = 2 if last == 1 else 4
        elif idx[i]:
            last = idx[i]
    return idx


def process_data(config_data: dict, log_directory: Path) -> pd.DataFrame:
    log_date = f'{config_data["year"]}-{config_data["month"]}-{config_data["day"]}'
    raw = read_group(Path(log_directory) / H5_NAME, GROUPS[log_date])
    t = raw["time_rel"].to_numpy(float)
    raw = raw[np.concatenate(([True], np.diff(t) > 1e-6))]
    raw = raw[raw["height"] > MIN_HEIGHT].reset_index(drop=True)
    t = raw["time_rel"].to_numpy(float)
    dt0 = float(np.median(np.diff(t)))

    num = raw.select_dtypes(include=[float, int]).interpolate(limit_direction="both")
    sp = max(1.0, SMOOTH_POS_S / dt0)
    sv = max(1.0, SMOOTH_VEL_S / dt0)
    pos = {k: gaussian_filter1d(num[c].to_numpy(float), sp)
           for k, c in (("x", "pos_east"), ("y", "pos_north"), ("z", "height"))}
    vel = {k: np.gradient(p, t) for k, p in pos.items()}
    acc = {k: np.gradient(gaussian_filter1d(v, sv), t) for k, v in vel.items()}

    # uniform grid
    tg = np.arange(t[0], t[-1], 1.0 / RESAMPLE_HZ)
    on = lambda a: np.interp(tg, t, np.asarray(a, float))  # noqa: E731
    fd = pd.DataFrame()
    for k in "xyz":
        fd[f"kite_position_{k}"] = on(num[{"x": "pos_east", "y": "pos_north", "z": "height"}[k]])
        fd[f"kite_velocity_{k}"] = on(vel[k])
        fd[f"kite_acceleration_{k}"] = on(acc[k])

    fd["ground_tether_force"] = on(num["force"])                       # N
    fd["ground_wind_speed"] = on(num["wind_vel"])                      # 6 m
    # compass FROM (deg) -> ENU direction the wind blows TO, ccw from east (deg),
    # the same formula as process_v3_data.py
    fd["ground_wind_direction"] = 360 - 90 - on(np.degrees(_rad(num["wind_dir"])))
    fd["tether_length"] = on(num["tether_length_reelout"])
    fd["tether_reelout_speed"] = on(num["v_reelout"])

    fd["kcu_set_depower"] = on(num["set_depower"])
    fd["kcu_set_steering"] = on(num["set_steering"])
    fd["kcu_actual_depower"] = on(num["rel_depower"])                  # %, 0 = full power
    fd["kcu_actual_steering"] = on(num["rel_steering"])                # %, -100..100

    fd["kite_apparent_windspeed"] = np.nan                             # pitot NaN on this flight
    fd["bridle_angle_of_attack"] = np.nan

    fd["kite_heading"] = on(np.unwrap(_rad(num["heading"])))
    fd["kite_elevation"] = on(_rad(num["elevation"]))
    fd["kite_course"] = on(np.unwrap(num["course"].to_numpy(float)))
    fd["kite_azimuth"] = -on(_rad(num["azimuth"]))                     # ccw, as process_v3_data.py

    fd["time"] = tg - tg[0]
    fd["unix_time"] = on(num["time"])
    fd["time_of_day"] = pd.to_datetime(fd["unix_time"], unit="s", utc=True).dt.tz_convert(
        "Europe/Amsterdam").dt.strftime("%H:%M:%S")
    fd["date"] = log_date

    state = np.round(on(num["system_state"])).astype(int)
    fd["flight_phase_index"] = phase_index(fd["tether_reelout_speed"].to_numpy(), state)
    fd["system_state"] = state
    fd["tether_azimuth_ground"] = fd["kite_azimuth"]
    fd["tether_elevation_ground"] = fd["kite_elevation"]
    # estimator fields of the _EST group, kept as diagnostics only
    for c in ("wind_speed_kite", "mech_power", "est_app_wind_kite", "app_wind_speed"):
        if c in num:
            fd[f"est2012_{c}"] = on(num[c])

    model = config_data["kite"]["model_name"]
    out = Path("processed_data") / "flight_data" / model
    os.makedirs(out, exist_ok=True)
    fd.to_csv(out / f"{model}_{log_date}.csv", index=False)
    print(f"processed {len(fd)} samples at {RESAMPLE_HZ:g} Hz, {fd.time.iloc[-1] / 60:.1f} min -> {out}")
    return fd
