"""Light step 5: the Hydra ROM's quasi-steady state against flight 27 (no EKF).

Per sample, the measured kinematics (r, beta, phi, chi, chi_dot, v_r) and a wind
estimate go in; the ROM solves the ground tension T, the tangential speed v_tau
and the steering u_s that holds the measured turn rate (the V3 validator's
--steering solved causality, examples/5_flight_data/validate_quasi_steady_state_v3.py).
Compared: T (load cell at the ground pulley), v_tau (XSens velocity) and v_a (pitot).

Depower: the flown rel_depower [%] is mapped linearly onto the ROM tape through
two anchors, the tapes that reproduce the reel-out and the reel-in (a flight_match,
as on the V3): u_p = tape_out at the median reel-out rel_depower, tape_in at the
median reel-in one. --scan sweeps one constant tape per phase to find them.

Wind (no EKF): 'log6'  = log law through the 6 m anemometer (300 s average), z0 given;
               'pitot' = horizontal wind at the kite from the measured apparent-wind
                         speed (load_4tu.add_wind_from_pitot), smoothed, then the
                         log law's friction velocity at the kite height.

    python qs_check_4tu.py DATA --tapes 1.80 2.20 [--wind log6 --z0 0.01] [--dt 1]
    python qs_check_4tu.py DATA --scan [--phase out]
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

import casadi as ca
import numpy as np
import pandas as pd
from scipy.ndimage import gaussian_filter1d

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(HERE))

from awetrim import SystemModel  # noqa: E402
from awetrim.environment.Wind import Wind  # noqa: E402
from awetrim.environment.profile_laws import friction_velocity  # noqa: E402
from awetrim.system.factory import create_system_model_from_yaml  # noqa: E402

import load_4tu  # noqa: E402

KITE = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12"


def prepare(data: Path, dt: float, wind: str, z0: float, vr: str = "kite",
            smooth_s: float = 10.0) -> pd.DataFrame:
    """Full-rate table -> smoothed rates and wind, decimated to ``dt``."""
    if data.suffix == ".parquet":
        df = pd.read_parquet(data)
    elif data.suffix == ".csv" and "phase" in pd.read_csv(data, nrows=1).columns:
        df = pd.read_csv(data, low_memory=False)
    else:
        df = load_4tu.load(data)
    df["phase"] = df.phase.fillna("").astype(str)
    df = df[np.isfinite(df.distance_radial) & np.isfinite(df.tension_tether_ground)].reset_index(drop=True)
    dt0 = float(np.median(np.diff(df.time)))
    # Course rate. One NaN would spread over the whole series through the
    # Gaussian filter, and the log has repeated time stamps (dt = 0): the
    # derivative is taken on the de-duplicated times and gaps are interpolated.
    t = df.time.to_numpy(float)
    keep = np.concatenate(([True], np.diff(t) > 1e-6))
    df = df[keep].reset_index(drop=True)
    t = df.time.to_numpy(float)
    chi = np.unwrap(df.angle_course.to_numpy())
    rate = pd.Series(np.gradient(chi, t)).replace([np.inf, -np.inf], np.nan)
    rate = rate.interpolate(limit_direction="both").to_numpy()
    df["timeder_angle_course"] = gaussian_filter1d(rate, sigma=max(1.0, 0.5 / dt0))
    n = max(1, int(round(smooth_s / dt0)))
    # radial speed: the kite's own (XSens, smoothed) or the winch's
    df["speed_radial_winch"] = df.speed_radial
    if vr == "kite":
        df["speed_radial"] = gaussian_filter1d(df.speed_radial_kite.to_numpy(), sigma=max(1.0, 0.5 / dt0))
    if wind in ("pitot", "est"):
        col = "wind_speed_kite_pitot" if wind == "pitot" else "wind_speed_kite_est"
        vw = pd.Series(df[col]).rolling(n, center=True, min_periods=n // 3).median()
        z = np.maximum(df.kite_height.to_numpy(), 5.0)
        df["speed_friction"] = friction_velocity(vw.to_numpy(), z, z0, xp=np)
    else:
        df["speed_friction"] = friction_velocity(df.wind_speed_6m_avg.to_numpy(), 6.0, z0, xp=np)
    step = max(1, int(round(dt / dt0)))
    return df.iloc[::step].reset_index(drop=True)


def depower_anchors(df: pd.DataFrame) -> tuple[float, float]:
    """Median rel_depower of reel-out and reel-in over the WHOLE prepared flight
    (taken before any cycle / phase filter, so a reel-out-only run maps alike)."""
    rd = df.rel_depower.to_numpy()
    return float(np.nanmedian(rd[df.phase == "out"])), float(np.nanmedian(rd[df.phase == "in"]))


def depower_map(df: pd.DataFrame, tape_out: float, tape_in: float, anchors) -> np.ndarray:
    rd_out, rd_in = anchors
    u_p = tape_out + (df.rel_depower.to_numpy() - rd_out) * (tape_in - tape_out) / (rd_in - rd_out)
    if not np.all(np.isfinite(u_p)):
        raise ValueError(f"non-finite depower map (anchors {anchors})")
    return u_p


class QSSolver:
    def __init__(self, z0: float):
        base = create_system_model_from_yaml(KITE / "system.yaml", steering_control="asymmetric")
        self.model = SystemModel(dof=3, quasi_steady=True, kite=base.kite, tether=base.tether,
                                 wind_model=Wind(wind_model="logarithmic", z0=z0, direction_wind=0))
        m = self.model
        self.unknowns = ["tension_tether_ground", "input_steering", "speed_tangential"]
        if m.has_turn_rate_law:
            self.unknowns.append("angle_roll")
        m.setup_qs_solver(self.unknowns, solver_options={
            "ipopt": {"print_level": 0, "sb": "yes", "max_iter": 400}, "print_time": False})
        self.solver = m._qs_solver
        self.alpha_fn = getattr(m, "_qs_alpha_function", None)
        self.alpha_stall = m.kite.aero_params.get("angle_of_attack_stall")
        self.out_fns = {k: m.extract_function(k) for k in
                        ("angle_of_attack", "speed_apparent_wind", "lift_coefficient", "drag_coefficient")}

    def solve(self, state: dict, guess):
        m = self.model
        p = np.asarray([state[k] for k in m._qs_inputs], float)
        if not np.all(np.isfinite(p)):
            raise ValueError(f"non-finite QS input: {dict(zip(m._qs_inputs, p))}")
        lbx, ubx, lbg, ubg = (np.asarray(v, float) for v in m.get_boundaries(state, self.unknowns))
        call = lambda x0: self.solver(x0=np.clip(x0, lbx, ubx), p=p, lbx=lbx, ubx=ubx, lbg=lbg, ubg=ubg)
        sol = call(np.asarray(guess, float))
        ok = float(np.linalg.norm(sol["g"])) < 1
        # pre-stall root wanted (as the V3 validator): retry from faster guesses
        if ok and self.alpha_fn is not None and self.alpha_stall is not None:
            iv = self.unknowns.index("speed_tangential")
            for f in (1.0, 1.5, 2.0):
                if float(self.alpha_fn(sol["x"], p)) < self.alpha_stall:
                    break
                g2 = np.asarray(guess, float).copy()
                g2[iv] = f * max(state["speed_tangential_meas"], 5.0)
                s2 = call(g2)
                if float(np.linalg.norm(s2["g"])) < 1 and float(self.alpha_fn(s2["x"], p)) < self.alpha_stall:
                    sol = s2
                    break
        x = np.asarray(sol["x"], float).ravel()
        res = {k: float(x[i]) for i, k in enumerate(self.unknowns)}
        g_norm = float(np.linalg.norm(np.asarray(sol["g"], float)))
        res["converged"] = bool(np.all(np.isfinite(x))) and np.isfinite(g_norm) and g_norm < 1
        full = {**state, **res}
        for k, f in self.out_fns.items():
            try:
                res[k] = float(f(*[full[n] for n in f.name_in()]))
            except KeyError:
                res[k] = np.nan
        return res, x


def run(df: pd.DataFrame, u_p: np.ndarray, z0: float, label: str = "") -> pd.DataFrame:
    qs = QSSolver(z0)
    rows, guess, t0 = [], None, time.time()
    for i, row in df.iterrows():
        state = {
            "distance_radial": row.distance_radial,
            "angle_elevation": row.angle_elevation,
            "angle_azimuth": row.angle_azimuth,
            "angle_course": row.angle_course,
            "speed_radial": row.speed_radial,
            "timeder_angle_course": row.timeder_angle_course,
            "speed_friction": row.speed_friction,
            "input_depower": float(u_p[i]),
            "input_steering": 0.0,
            "speed_tangential_meas": row.speed_tangential,
        }
        # Root selection: the QS residual has several roots (a fast low-alpha one
        # in reel-in especially); each sample starts from the MEASURED T and
        # v_tau, the previous sample's root is only the fallback. This picks the
        # root nearest the flight -- a selection, stated with the results.
        g_meas = [max(row.tension_tether_ground, 300.0), 0.0, max(row.speed_tangential, 3.0)]
        if "angle_roll" in qs.unknowns:
            g_meas.append(0.0)
        res, x = qs.solve(state, g_meas)
        if not res["converged"] and guess is not None:
            res, x = qs.solve(state, guess)
        guess = x if res["converged"] else guess
        rows.append({"time": row.time, "cycle": row.cycle, "phase": row.phase,
                     "input_depower": u_p[i], **res})
        if (i + 1) % 200 == 0:
            print(f"  {label} {i + 1}/{len(df)}  {time.time() - t0:.0f} s", flush=True)
    out = pd.DataFrame(rows)
    for c in ("tension_tether_ground", "speed_tangential", "speed_apparent_wind"):
        out[c + "_pred"] = out.pop(c) if c in out else np.nan
    out["tension_tether_ground_meas"] = df.tension_tether_ground.to_numpy()
    out["speed_tangential_meas"] = df.speed_tangential.to_numpy()
    out["speed_apparent_wind_meas"] = df.speed_apparent_wind_meas.to_numpy()
    out["speed_radial"] = df.speed_radial.to_numpy()
    out["rel_depower"] = df.rel_depower.to_numpy()
    out["rel_steering"] = df.rel_steering.to_numpy() if "rel_steering" in df else np.nan
    out["kite_height"] = df.kite_height.to_numpy()
    return out


def summary(out: pd.DataFrame) -> str:
    lines = []
    for ph in ("out", "in"):
        d = out[(out.phase == ph) & out.converged]
        if d.empty:
            continue
        e = lambda c: 100 * np.nanmedian(d[c + "_pred"] / d[c + "_meas"] - 1)
        conv = 100 * np.mean(out[out.phase == ph].converged)
        lines.append(f"reel-{ph:3s}: n {len(d):5d} ({conv:5.1f} % conv)  median error T {e('tension_tether_ground'):+6.1f} %"
                     f"  v_tau {e('speed_tangential'):+6.1f} %  v_a {e('speed_apparent_wind'):+6.1f} %"
                     f"  alpha med {np.degrees(np.nanmedian(d.angle_of_attack)):5.1f} deg"
                     f"  |u_s| p95 {np.nanpercentile(np.abs(d.input_steering), 95):.3f}")
    return "\n".join(lines)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("data", type=Path, help="raw 4TU csv/h5 or load_4tu.py --out table")
    ap.add_argument("--tapes", nargs=2, type=float, default=(1.80, 2.20), metavar=("OUT", "IN"))
    ap.add_argument("--wind", choices=("log6", "pitot", "est"), default="est",
                    help="est: the _EST group's wind_speed_kite (default); pitot: from app_wind_kite "
                    "(NaN on flight 27); log6: 6 m anemometer + log law")
    ap.add_argument("--vr", choices=("kite", "winch"), default="kite",
                    help="radial speed: the kite's (XSens) or v_reelout (default %(default)s)")
    ap.add_argument("--z0", type=float, default=0.01, help="roughness [m] (default %(default)s)")
    ap.add_argument("--dt", type=float, default=1.0, help="sample spacing [s]")
    ap.add_argument("--t-range", nargs=2, type=float, default=None, help="time window [s]")
    ap.add_argument("--cycles", default=None, help="e.g. 3-10")
    ap.add_argument("--scan", action="store_true", help="constant tape per phase over the ROM band")
    ap.add_argument("--scan-range", nargs=2, type=float, default=(1.75, 2.25), metavar=("LO", "HI"),
                    help="tapes of --scan, in steps of 0.05 m (default %(default)s)")
    ap.add_argument("--phase", choices=("out", "in", "both"), default="both")
    ap.add_argument("--out", type=Path, default=HERE / "out")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)

    df = prepare(a.data, a.dt, a.wind, a.z0, a.vr)
    anchors = depower_anchors(df)
    if a.t_range:
        df = df[df.time.between(*a.t_range)]
    if a.cycles:
        lo, _, hi = a.cycles.partition("-")
        df = df[df.cycle.between(int(lo), int(hi or lo))]
    df = df[df.phase != ""] if a.phase == "both" else df[df.phase == a.phase]
    df = df.reset_index(drop=True)
    tag = f"{a.wind}_z0{a.z0:g}_vr{a.vr}"
    print(f"{len(df)} samples, cycles {df.cycle.min()}..{df.cycle.max()}, wind {tag}")

    if a.scan:
        rows = []
        for tape in np.round(np.arange(a.scan_range[0], a.scan_range[1] + 0.001, 0.05), 3):
            out = run(df, np.full(len(df), tape), a.z0, label=f"tape {tape}")
            for ph in ("out", "in"):
                d = out[(out.phase == ph) & out.converged]
                if d.empty:
                    continue
                rows.append({"tape": tape, "phase": ph, "n": len(d),
                             "conv": np.mean(out[out.phase == ph].converged),
                             "T_err": np.nanmedian(d.tension_tether_ground_pred / d.tension_tether_ground_meas - 1),
                             "vtau_err": np.nanmedian(d.speed_tangential_pred / d.speed_tangential_meas - 1),
                             "va_err": np.nanmedian(d.speed_apparent_wind_pred / d.speed_apparent_wind_meas - 1)})
            print(pd.DataFrame(rows).tail(2).to_string(index=False), flush=True)
        scan = pd.DataFrame(rows)
        scan.to_csv(a.out / f"scan_{tag}.csv", index=False)
        print(scan.to_string(index=False))
    else:
        u_p = depower_map(df, *a.tapes, anchors)
        print(f"depower map: rel_depower {anchors[0]:.1f} % -> {a.tapes[0]} m, {anchors[1]:.1f} % -> {a.tapes[1]} m")
        out = run(df, u_p, a.z0)
        f = a.out / f"qs_{tag}_{a.tapes[0]:.2f}_{a.tapes[1]:.2f}.csv"
        out.to_csv(f, index=False)
        print(summary(out))
        print("wrote", f)
