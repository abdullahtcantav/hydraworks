"""Step-5 (light, no EKF) figures of the Hydra report: the ROM against flight 27.

Inputs (hydraworks/step5/): DF_2012_06_23_1_EST.csv (load_4tu.py), the
scans out/scan_*.csv and the reel-out run out/all/qs_log6_z00.0002_vrkite_2.06_2.25.csv
(qs_check_4tu.py). NOTES sect. 33.

    python make_step5_figures.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra_style import (AQUA, BAND, BLUE, MUTED, ORANGE, ROOT, TEXT2, apply, end_label,  # noqa: E402
                         limit, save)

sys.path.insert(0, str(ROOT / "src"))
from awetrim.environment.profile_laws import log_law  # noqa: E402

S5 = Path(__file__).resolve().parents[1] / "step5"
FLIGHT = S5 / "DF_2012_06_23_1_EST.csv"
RUN = S5 / "out" / "all" / "qs_log6_z00.0002_vrkite_2.06_2.25.csv"
TRAIN = (11, 15)
SKIP = (20, 26)          # parking, altitude test
TAPE_OUT = 2.06
AREA, RHO = 10.22, 1.225
ROM_CL_BAND_END = 0.52   # ROM C_L of the reel-in roots at the band end, 2.25 m (sect. 33)

SCANS = [  # (file, label, color)
    ("scan_log6_z00.0002_vrkite.csv", "6 m log law, z0 = 0.0002 m", BLUE),
    ("scan_log6_z00.01_vrkite.csv", "6 m log law, z0 = 0.01 m", AQUA),
    ("scan_est_z00.1_vrkite.csv", "estimator wind at the kite (_EST)", ORANGE),
]


def flight():
    d = pd.read_csv(FLIGHT, low_memory=False)
    d["phase"] = d.phase.fillna("")
    return d


def fig_scan():
    fig, axes = plt.subplots(1, 2, figsize=(9.2, 3.6), sharex=True)
    for name, lab, col in SCANS:
        s = pd.read_csv(S5 / "out" / name)
        s = s[s.phase == "out"]
        for ax, c in zip(axes, ("T_err", "vtau_err")):
            ax.plot(s.tape, 100 * s[c], color=col, marker="o", ms=3.5, label=lab)
    for ax, title in zip(axes, ("(a) Ground tension, median error", "(b) Tangential speed, median error")):
        ax.axhline(0, color=TEXT2, lw=0.9)
        limit(ax, TAPE_OUT, f"match {TAPE_OUT} m", axis="x")
        ax.set_title(title)
        ax.set_xlabel("ROM power-tape length u_p, held constant [m]")
        ax.set_ylabel("predicted / measured - 1 [%]")
    axes[0].set_ylim(-60, 300)
    axes[1].set_ylim(-25, 70)
    axes[0].legend(loc="upper right")
    fig.suptitle("Flight 27, reel-out of cycles 11-15: where the ROM reproduces the flight", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "F5h_1_depower_scan")


def fig_timeseries(cycles=(16, 18)):
    d = flight()
    o = pd.read_csv(RUN)
    d = d[d.cycle.between(*cycles)]
    o = o[o.cycle.between(*cycles) & o.converged]
    t0 = d.time.min()
    fig, axes = plt.subplots(3, 1, figsize=(9.2, 6.4), sharex=True)
    for ax in axes:  # reel-in shading
        inn = (d.phase == "in").to_numpy()
        tt = d.time.to_numpy() - t0
        edges = np.flatnonzero(np.diff(np.r_[0, inn.astype(int), 0]))
        for a, b in zip(edges[::2], edges[1::2]):
            ax.axvspan(tt[a], tt[b - 1], color=BAND, lw=0, zorder=0)
    axes[0].plot(d.time - t0, d.tension_tether_ground / 1e3, color=MUTED, lw=1, label="measured")
    axes[0].plot(o.time - t0, o.tension_tether_ground_pred / 1e3, ".", color=BLUE, ms=3, label="ROM, quasi-steady")
    axes[0].set_ylabel("ground tension [kN]")
    axes[0].legend(loc="upper right", ncol=2)
    axes[1].plot(d.time - t0, d.speed_tangential, color=MUTED, lw=1)
    axes[1].plot(o.time - t0, o.speed_tangential_pred, ".", color=BLUE, ms=3)
    axes[1].set_ylabel("v_tau [m/s]")
    axes[2].plot(d.time - t0, d.speed_radial, color=MUTED, lw=1, label="v_r (winch)")
    axes[2].set_ylabel("v_r [m/s]")
    ax2 = axes[2].twinx()
    ax2.plot(d.time - t0, d.rel_depower, color=ORANGE, lw=1.2)
    ax2.set_ylabel("rel_depower [%]", color=ORANGE)
    ax2.grid(False)
    ax2.spines["right"].set_visible(True)
    axes[2].set_xlabel(f"time from {t0:.0f} s [s]  (shaded: reel-in, not predicted)")
    axes[0].set_title(f"Flight 27, cycles {cycles[0]}-{cycles[1]} (hold-out): measured inputs, ROM at "
                      f"u_p = {TAPE_OUT} m, 6 m log wind z0 = 0.0002 m")
    fig.tight_layout()
    save(fig, "F5h_2_timeseries_holdout")


def fig_errors_and_force_coefficient():
    o = pd.read_csv(RUN)
    o = o[o.converged & ~o.cycle.isin(SKIP)]
    o["eT"] = 100 * (o.tension_tether_ground_pred / o.tension_tether_ground_meas - 1)
    o["ev"] = 100 * (o.speed_tangential_pred / o.speed_tangential_meas - 1)
    g = o.groupby("cycle")[["eT", "ev"]].median()
    train = g.index.to_series().between(*TRAIN)

    d = flight()
    d = d[d.cycle.between(6, 27) & ~d.cycle.isin(SKIP)]
    vw = log_law(np.maximum(d.kite_height.to_numpy(), 5), d.wind_speed_6m_avg.to_numpy(), 6.0, 0.0002, xp=np)
    va = np.c_[vw - d.kite_vel_x, -d.kite_vel_y, -d.kite_vel_z]
    cr = d.tension_tether_ground / (0.5 * RHO * np.sum(va**2, axis=1) * AREA)

    fig, (a1, a2) = plt.subplots(1, 2, figsize=(9.2, 3.6), gridspec_kw={"width_ratios": [1.6, 1]})
    x = np.arange(len(g))
    for col, lab, off, colr in (("eT", "tension", -0.17, BLUE), ("ev", "v_tau", 0.17, AQUA)):
        a1.bar(x + off, g[col], width=0.32, color=colr, label=lab)
    a1.set_xticks(x, [str(c) for c in g.index], fontsize=8)
    for i in np.flatnonzero(train.to_numpy()):
        a1.axvspan(i - 0.5, i + 0.5, color=BAND, lw=0, zorder=0)
    a1.axhline(0, color=TEXT2, lw=0.9)
    a1.set_xlabel("cycle (shaded: the five cycles the tape was matched on)")
    a1.set_ylabel("median error per cycle [%]")
    a1.set_title("(a) Reel-out, per cycle")
    a1.legend(loc="upper left", ncol=2)

    data = [cr[(d.phase == "out").to_numpy()], cr[(d.phase == "in").to_numpy()]]
    bp = a2.boxplot(data, widths=0.5, showfliers=False, patch_artist=True,
                    medianprops=dict(color="white", lw=2))
    for patch, c in zip(bp["boxes"], (BLUE, ORANGE)):
        patch.set_facecolor(c)
        patch.set_edgecolor(c)
    a2.set_xticks([1, 2], ["reel-out", "reel-in"])
    limit(a2, ROM_CL_BAND_END, f"ROM C_L at band end 2.25 m: {ROM_CL_BAND_END}", side="above", where="left")
    a2.set_ylim(0, 1.0)
    a2.set_ylabel("T / (q A) [-]")
    a2.set_title("(b) Force coefficient the flight needs")
    fig.tight_layout()
    save(fig, "F5h_3_errors_and_force_coefficient")


EKF_SCAN = S5 / "out" / "ekf" / "scan_ekf_z00.0002.csv"
EKF_RUN = S5 / "out" / "ekf" / "qs_ekf_z00.0002_1.98_2.25.csv"
TAPE_EKF = 1.98


def fig_ekf():
    """(a) scan with the EKF wind, (b) EKF wind vs wing C_D per cycle, (c) T error vs EKF wind."""
    sys.path.insert(0, str(S5))
    import qs_check_ekf as K
    from awetrim.flight_data import load_flight

    df = K.prepare_ekf(K.H5, 0.0002)
    e = load_flight(K.H5).ekf
    df["CDw"] = e.wing_drag_coefficient.to_numpy(float)
    d = df[(df.phase == "out") & df.cycle.between(6, 27) & ~df.cycle.isin(SKIP)]
    g = d.groupby("cycle").agg(vw=("wind_speed_kite_ekf", "median"), CDw=("CDw", "median"))
    o = pd.read_csv(EKF_RUN)
    o = o[o.converged & ~o.cycle.isin(SKIP)]
    g["eT"] = 100 * (o.tension_tether_ground_pred / o.tension_tether_ground_meas - 1).groupby(o.cycle).median()
    train = g.index.to_series().between(*TRAIN).to_numpy()

    fig, (a1, a2, a3) = plt.subplots(1, 3, figsize=(10.5, 3.5))
    s = pd.read_csv(EKF_SCAN)
    s = s[s.phase == "out"]
    a1.plot(s.tape, 100 * s.T_err, color=BLUE, marker="o", ms=3.5, label="tension")
    a1.plot(s.tape, 100 * s.vtau_err, color=AQUA, marker="o", ms=3.5, label="v_tau")
    a1.axhline(0, color=TEXT2, lw=0.9)
    limit(a1, TAPE_EKF, f"{TAPE_EKF} m", axis="x")
    a1.set_xlabel("ROM power-tape length u_p [m]")
    a1.set_ylabel("median error, cycles 11-15 [%]")
    a1.set_title("(a) Depower scan, EKF wind")
    a1.legend(loc="upper right")

    for ax, ycol, ylab, title in ((a2, "CDw", "EKF wing C_D [-]", "(b) EKF wind vs drag"),
                                  (a3, "eT", "ROM tension error [%]", "(c) Error follows the EKF wind")):
        ax.scatter(g.vw[~train], g[ycol][~train], color=BLUE, s=22, label="hold-out")
        ax.scatter(g.vw[train], g[ycol][train], color=ORANGE, s=22, label="cycles 11-15")
        r = np.corrcoef(g.vw, g[ycol])[0, 1]
        ax.annotate(f"r = {r:+.2f}", (0.04, 0.92), xycoords="axes fraction", color=TEXT2, fontsize=9)
        ax.set_xlabel("EKF wind at the kite, reel-out median [m/s]")
        ax.set_ylabel(ylab)
        ax.set_title(title)
    a3.axhline(0, color=TEXT2, lw=0.9)
    a2.legend(loc="lower right")
    fig.suptitle("Flight 27 with the EKF (no pitot): per-cycle reel-out medians", x=0.01, ha="left",
                 fontsize=10.5, fontweight="bold")
    fig.tight_layout()
    save(fig, "F5h_4_ekf_wind_drag")


if __name__ == "__main__":
    apply()
    fig_scan()
    fig_timeseries()
    fig_errors_and_force_coefficient()
    fig_ekf()
    print("written F5h_1..4")
