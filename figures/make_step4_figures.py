"""Step-4 figures of the Hydra (full cycle, power curve, reel-out examples).

venv/Scripts/python.exe hydraworks/figures/make_step4_figures.py
-> hydraworks/figures/F4h_*.png/.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra_style import (AQUA, BAND, BLUE, MUTED, ORANGE, RAMP, RES, ROOT, TEXT, TEXT2,  # noqa: E402
                         YELLOW, apply, end_label, limit, save)

from awetrim.kinematics.parametrized_patterns import periodic_bspline_basis_matrix  # noqa: E402

FC = RES / "optimization" / "full_cycle"
V3_CURVE = ROOT / "results" / "LEI-V3-KITE" / "optimization" / "power_curve" / "power_curve.csv"
SEED = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12" / "cycle_configs" / "full_cycle_periodic_from_exp.yaml"
ROM = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12" / "rom_config_aerostructural.yaml"
TAG = "wind_{w}at6m_explog_z0_0.0002"
US_BOX, UP_BAND, AOA_MAX, T_FLOOR = 0.2143, (1.75, 2.25), 9.62, 447.8
# the tension rating the cycles were optimised with: system.yaml's drum (8.4 kN since 2026-11-18)
T_MAX = float(yaml.safe_load((ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12" / "system.yaml").read_text())
              ["components"]["ground_station"]["drums"][0]["max_tether_force"])


def winds():
    """The converged winds of the power curve."""
    pc = pd.read_csv(RES / "optimization" / "power_curve" / "power_curve.csv")
    return [int(w) if float(w).is_integer() else float(w) for w in pc.wind_m_s[pc.converged]]


def limits_row(w):
    d, _ = cycle_csv(w)
    ro = d.speed_radial > 0
    return {"w": w, "T": d.tension_tether_ground.max() / 1e3,
            "floor": 100 * np.mean(d.input_depower[ro] < UP_BAND[0] + 5e-4),
            "us": d.input_steering.abs().max(),
            "aoa": np.degrees(d.angle_of_attack).max(),
            "vr": d.speed_radial.max()}


def regime(row):
    """What binds the cycle at one wind, besides the depower band (always)."""
    if row["T"] >= 0.99 * T_MAX / 1e3:
        return f"{T_MAX / 1e3:.1f} kN rating"
    if row["us"] >= 0.99 * US_BOX:
        return "steering + AoA box" if row["aoa"] >= AOA_MAX - 0.05 else "steering box"
    return "depower band"


def cycle_csv(w, curve=True):
    name = f"full_cycle_optimized_{TAG.format(w=w)}" + (f"_curve_w{w}" if curve else "")
    return pd.read_csv(FC / f"{name}.csv"), yaml.safe_load((FC / f"{name}.yaml").read_text())


def path_deg(config, s):
    p = config["reelout"]["path_parameters"]
    B = periodic_bspline_basis_matrix((np.asarray(s) - p["s_init"]) / (p["s_final"] - p["s_init"]), p["M"])
    return np.degrees(B @ np.asarray(p["C_phi"])), np.degrees(B @ np.asarray(p["C_beta"]))


def time_of(d):
    ds = np.diff(d.s.to_numpy())
    sd = d.s_dot.to_numpy()
    dt = ds / (0.5 * (sd[1:] + sd[:-1]))
    return np.concatenate([[0.0], np.cumsum(dt)])


def closed_cycle(d):
    """(period [s], mean power [kW]) of a periodic cycle (s in [0, 1)), INCLUDING the seam interval from the last
    node back to the first; the node CSV stops one interval short, so time_of(d)[-1] is not the period."""
    s = np.append(d.s.to_numpy(), d.s.iloc[0] + 1.0)
    sd = np.append(d.s_dot.to_numpy(), d.s_dot.iloc[0])
    p = d.tension_tether_ground.to_numpy() * d.speed_radial.to_numpy()
    p = np.append(p, p[0])
    t = np.concatenate([[0.0], np.cumsum(np.diff(s) / (0.5 * (sd[1:] + sd[:-1])))])
    return t[-1], np.trapezoid(p, t) / t[-1] / 1e3


def mean_power_kw(d):
    return closed_cycle(d)[1]


# ---------------------------------------------------------------- power curve
def fig_power_curve():
    hy = pd.read_csv(RES / "optimization" / "power_curve" / "power_curve.csv")
    v3 = pd.read_csv(V3_CURVE)
    fig, (ax, bx) = plt.subplots(2, 1, figsize=(6.4, 5.6), sharex=True,
                                 gridspec_kw={"height_ratios": [2.2, 1], "hspace": 0.12})
    ax.plot(v3.wind_m_s, v3.power_kW, color=ORANGE, marker="o", ms=4, zorder=3)
    ax.plot(hy.wind_m_s, hy.power_kW, color=BLUE, marker="o", ms=5, zorder=4)
    end_label(ax, v3.wind_m_s.iloc[-1], v3.power_kW.iloc[-1], "LEI-V3", dx=-30, dy=-12)
    end_label(ax, hy.wind_m_s.iloc[-1], hy.power_kW.iloc[-1], "Hydra", dx=6)
    # what binds at each wind (computed from each optimum), as one note in the empty corner
    groups = {}
    for w in winds():
        groups.setdefault(regime(limits_row(w)), []).append(w)
    lines = ["Hydra, binding besides the ROM depower band:"]
    for label, ws in groups.items():
        span = f"{ws[0]}" if len(ws) == 1 else f"{ws[0]}-{ws[-1]}"
        if label != "depower band":
            lines.append(f"  {span} m/s: {label}")
    ax.text(0.98, 0.04, "\n".join(lines), transform=ax.transAxes, ha="right", va="bottom",
            fontsize=8, color=TEXT2)
    ax.legend(handles=[Line2D([], [], color=BLUE, marker="o", ms=5, label="Genetrix Hydra 14 m"),
                       Line2D([], [], color=ORANGE, marker="o", ms=4, label="LEI-V3")],
              loc="upper left")
    ax.set_ylabel("cycle-average power [kW]")
    ax.set_title("Full-cycle power curve, same wind profile and drum envelope")
    ax.set_ylim(0, None)
    merged = hy.merge(v3, on="wind_m_s", suffixes=("_h", "_v"))
    ratio = merged.power_kW_h / merged.power_kW_v
    bx.plot(merged.wind_m_s, ratio, color=BLUE, marker="o", ms=5)
    limit(bx, 10.22 / 19.75, "reference-area ratio 0.52", where="left")
    for w, r in zip(merged.wind_m_s, ratio):
        bx.annotate(f"{r:.2f}", (w, r), xytext=(0, -13), textcoords="offset points",
                    ha="center", fontsize=8, color=TEXT2)
    bx.set_ylim(0, max(0.7, float(ratio.max()) * 1.18))
    bx.set_ylabel("Hydra / V3")
    bx.set_xlabel("wind speed at 6 m [m/s] (explog profile)")
    bx.set_xlim(3.6, 12.4)
    fig.text(0.01, -0.02, "Hydra: step-3 ROM (Billow full, KCU 12.2 m), assumed winch law; "
             "LEI-V3: shipped ROM, run of 2026-11-10. Same optimiser and stages.",
             fontsize=7.5, color=MUTED)
    save(fig, "F4h_1_power_curve")


# -------------------------------------------------------- full cycle at 6 m/s
def colored_path(ax, az, el, reelin, lw=2.2):
    pts = np.column_stack([az, el]).reshape(-1, 1, 2)
    segs = np.concatenate([pts[:-1], pts[1:]], axis=1)
    colors = [ORANGE if r else BLUE for r in reelin[:-1]]
    ax.add_collection(LineCollection(segs, colors=colors, linewidths=lw, zorder=3, capstyle="round"))


def fig_full_cycle():
    d, cfg = cycle_csv(6)  # the power curve's 6 m/s optimum (same run as F4h_1, F4h_3, F4h_4)
    seed = yaml.safe_load(SEED.read_text())
    s = d.s.to_numpy()
    az, el = path_deg(cfg, s)
    ss = np.linspace(0, 1, 600)
    saz, sel = path_deg(seed, ss)
    reelin = d.speed_radial.to_numpy() < 0
    t = time_of(d)
    P = d.tension_tether_ground.to_numpy() * d.speed_radial.to_numpy() / 1e3

    fig = plt.figure(figsize=(12, 6.6))
    gs = fig.add_gridspec(6, 2, width_ratios=[1.05, 1], hspace=0.18, wspace=0.18)
    ax = fig.add_subplot(gs[:, 0])
    ax.plot(saz, sel, color=MUTED, lw=1.2, ls=(0, (4, 3)), zorder=2)
    colored_path(ax, az, el, reelin)
    ax.plot(az[0], el[0], "o", color=TEXT, ms=5, zorder=4)
    ax.annotate("s = 0", (az[0], el[0]), xytext=(6, -2), textcoords="offset points", fontsize=8, color=TEXT2)
    ax.set_xlim(min(az.min(), saz.min()) - 3, max(az.max(), saz.max()) + 3)
    ax.set_ylim(min(el.min(), sel.min()) - 3, max(el.max(), sel.max()) + 3)
    ax.set_aspect("equal")
    ax.set_xlabel("azimuth [deg]")
    ax.set_ylabel("elevation [deg]")
    ax.set_title(f"Optimised cycle at 6 m/s: {mean_power_kw(d):.2f} kW, {closed_cycle(d)[0]:.0f} s")
    ax.legend(handles=[Line2D([], [], color=BLUE, label="reel-out"),
                       Line2D([], [], color=ORANGE, label="reel-in"),
                       Line2D([], [], color=MUTED, ls=(0, (4, 3)), lw=1.2, label="seed")],
              loc="lower left")

    rows = [
        ("r [m]", d.distance_radial, None),
        ("$F_t$ [kN]", d.tension_tether_ground / 1e3, [(T_FLOOR / 1e3, "floor 0.45 kN", "above", 0.42)]),
        ("$P$ [kW]", pd.Series(P), [(0.0, None, "above", "right")]),
        ("$u_s$ [-]", d.input_steering, [(US_BOX, "ROM box", "below", 0.88), (-US_BOX, None, "above", "right")]),
        ("$l_{dp}$ [m]", d.input_depower, [(UP_BAND[0], "ROM band", "above", 0.42), (UP_BAND[1], None, "below", "right")]),
        ("AoA [deg]", np.degrees(d.angle_of_attack), [(AOA_MAX, "AoA box (stall 12.6 - 3)", "below", 0.005)]),
    ]
    axes = []
    for i, (label, y, lims) in enumerate(rows):
        bx = fig.add_subplot(gs[i, 1], sharex=axes[0] if axes else None)
        axes.append(bx)
        for a, b in _runs(reelin):
            bx.axvspan(t[a], t[b], color=BAND, lw=0, zorder=0)
        bx.plot(t, np.asarray(y), color=BLUE, lw=1.6)
        for value, text, side, where in lims or []:
            limit(bx, value, text, side=side, where=where)
        bx.set_ylabel(label, fontsize=8.5)
        bx.tick_params(labelsize=8)
        if i < len(rows) - 1:
            bx.tick_params(labelbottom=False)
    axes[0].set_title("Optimised time series (grey band: reel-in)")
    fig.align_ylabels(axes)
    axes[-1].set_xlabel("time [s]")
    save(fig, "F4h_2_full_cycle_6ms")


def _runs(mask):
    out, start = [], None
    for i, m in enumerate(mask):
        if m and start is None:
            start = i
        if not m and start is not None:
            out.append((start, i))
            start = None
    if start is not None:
        out.append((start, len(mask) - 1))
    return out


# ---------------------------------------------------- active limits vs wind
def fig_limits():
    r = pd.DataFrame([limits_row(w) for w in winds()])
    fig, axs = plt.subplots(2, 2, figsize=(8.4, 5.4), sharex=True)
    panels = [
        (axs[0, 0], "T", "max tension [kN]", T_MAX / 1e3, f"tether / drum {T_MAX / 1e3:.1f} kN"),
        (axs[0, 1], "floor", "reel-out at the band end [%]", None, None),
        (axs[1, 0], "us", "max |steering| [-]", US_BOX, "ROM box 0.214"),
        (axs[1, 1], "aoa", "max AoA [deg]", AOA_MAX, "AoA box 9.62"),
    ]
    for ax, key, label, lim, text in panels:
        ax.plot(r.w, r[key], color=BLUE, marker="o", ms=5)
        if lim is not None:
            limit(ax, lim, text, where="left", side="below")
        ax.set_title(label)
    axs[0, 1].set_ylim(0, 100)
    axs[1, 0].set_ylim(0, 0.25)
    axs[1, 1].set_ylim(0, 11)
    axs[0, 0].set_ylim(0, T_MAX / 1e3 * 1.15)
    for ax in axs[1]:
        ax.set_xlabel("wind speed at 6 m [m/s]")
    fig.suptitle("What binds the Hydra's optimal cycle, per wind", x=0.01, ha="left",
                 fontweight="bold", fontsize=11)
    fig.text(0.01, -0.02, "Reel-out depower sits on the ROM band's powered end (1.75 m); steering / AoA boxes "
             f"bind at low wind, the {T_MAX / 1e3:.1f} kN rating at high wind.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "F4h_3_limits_vs_wind")


# -------------------------------------------------------- cycles per wind
def fig_cycles_by_wind():
    power = pd.read_csv(RES / "optimization" / "power_curve" / "power_curve.csv").set_index("wind_m_s")
    ws = winds()
    nrow = -(-len(ws) // 3)
    fig = plt.figure(figsize=(11.5, 3.0 * nrow + 3.2))
    gs = fig.add_gridspec(nrow + 1, 3, height_ratios=[1] * nrow + [1.05], hspace=0.42, wspace=0.12)
    paths = []
    for i, w in enumerate(ws):
        ax = fig.add_subplot(gs[i // 3, i % 3])
        d, cfg = cycle_csv(w)
        az, el = path_deg(cfg, d.s.to_numpy())
        colored_path(ax, az, el, d.speed_radial.to_numpy() < 0, lw=1.6)
        ax.set_xlim(-62, 55)
        ax.set_ylim(5, 85)
        ax.set_aspect("equal")
        ax.set_title(f"{w} m/s: {power.loc[w, 'power_kW']:.2f} kW, {closed_cycle(d)[0]:.0f} s")
        if i % 3:
            ax.tick_params(labelleft=False)
        else:
            ax.set_ylabel("elevation [deg]")
        if i // 3 == nrow - 1 or i + 3 >= len(ws):
            ax.set_xlabel("azimuth [deg]")
        else:
            ax.tick_params(labelbottom=False)
        paths.append((w, d))
    fig.axes[0].legend(handles=[Line2D([], [], color=BLUE, label="reel-out"),
                                Line2D([], [], color=ORANGE, label="reel-in")], loc="lower left")
    bx = fig.add_subplot(gs[nrow, :])
    ramp = plt.matplotlib.colors.LinearSegmentedColormap.from_list("r", RAMP)
    for k, (w, d) in enumerate(paths):
        color = ramp(k / max(len(paths) - 1, 1))
        t = time_of(d)
        bx.plot(t, d.distance_radial, color=color, lw=1.6)
    sm = plt.cm.ScalarMappable(cmap=ramp, norm=plt.Normalize(paths[0][0], paths[-1][0]))
    cb = fig.colorbar(sm, ax=bx, pad=0.01, fraction=0.03)
    cb.set_label("wind at 6 m [m/s]", fontsize=8)
    bx.set_xlabel("time [s]")
    bx.set_ylabel("radial distance r [m]")
    bx.set_title("Tether length over the cycle (darker = stronger wind)")
    fig.suptitle(f"Optimised Hydra cycles, {ws[0]}-{ws[-1]} m/s at 6 m", x=0.01, ha="left",
                 fontweight="bold", fontsize=11, y=0.94)
    save(fig, "F4h_4_cycles_by_wind")


# ------------------------------------------------------ reel-out examples
def fig_reelout():
    from matplotlib.colors import LinearSegmentedColormap

    import re

    cmap = LinearSegmentedColormap.from_list("ramp", RAMP)
    logs = Path(__file__).resolve().parents[1] / "step4"

    def seed_and_optimum_kw(log_name):
        """First and last Phase.energy_metrics avg_power of a run's log: seed, optimum [kW]."""
        raw = (logs / log_name).read_bytes()
        # PowerShell 5.1 '>' writes UTF-16; Git Bash and Python write UTF-8
        text = raw.decode("utf-16") if raw[:2] in (b"\xff\xfe", b"\xfe\xff") else raw.decode("utf-8", "replace")
        powers = [float(p) / 1e3 for p in re.findall(r"'avg_power': ([-0-9.eE+]+)", text)]
        if len(powers) < 2:
            raise SystemExit(f"{logs / log_name}: no seed / optimum avg_power found; run the example "
                             "with its output redirected there (see RUNBOOK.md)")
        return powers[0], powers[-1]

    cases = [("downloops", "Downloop", "8 m/s at 100 m", *seed_and_optimum_kw("downloop_hydra.log")),
             ("helix", "Helix", "10 m/s at 100 m", *seed_and_optimum_kw("helix_hydra.log"))]
    fig, axs = plt.subplots(2, 2, figsize=(11, 7.4), gridspec_kw={"width_ratios": [1, 1.3]})
    for row, (folder, name, wind, seed_kw, opt_kw) in enumerate(cases):
        f = next((RES / "optimization" / folder).glob("*_timeseries.csv"))
        d = pd.read_csv(f)
        t = d["t"].to_numpy()
        az, el = np.degrees(d.angle_azimuth), np.degrees(d.angle_elevation)
        P = d.tension_tether_ground * d.speed_radial / 1e3
        ax, bx = axs[row]
        ax.plot(az, el, color=MUTED, lw=0.6, zorder=2)
        sc = ax.scatter(az, el, c=P, cmap=cmap, s=12, zorder=3)
        ax.set_aspect("equal")
        ax.set_xlabel("azimuth [deg]")
        ax.set_ylabel("elevation [deg]")
        ax.set_title(f"{name}, {wind}")
        cb = fig.colorbar(sc, ax=ax, shrink=0.75, pad=0.03)
        cb.set_label("power [kW]", fontsize=8)
        bx.plot(t, P, color=BLUE, lw=1.6)
        bx.axhline(opt_kw, color=TEXT2, lw=0.9, ls=(0, (1, 2)))
        bx.annotate(f"mean {opt_kw:.2f} kW", (0.0, opt_kw), xycoords=("axes fraction", "data"),
                    xytext=(4, 4), textcoords="offset points", fontsize=8.5, color=TEXT2)
        bx.set_ylabel("power [kW]")
        bx.set_xlabel("time [s]")
        bx.set_title(f"{name}: seed {seed_kw:.2f} kW -> optimised {opt_kw:.2f} kW")
    fig.text(0.01, -0.01, "Seeds sized by size_reelout_seed to the turns the Hydra holds; optimised path, "
             "depower (ends at 1.75 m, the ROM band) and reel speed (force law).",
             fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "F4h_5_reelout_examples")


if __name__ == "__main__":
    apply()
    fig_power_curve()
    fig_full_cycle()
    fig_limits()
    fig_cycles_by_wind()
    fig_reelout()
