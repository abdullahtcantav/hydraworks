"""Step-3 figures of the Hydra (sweep coverage, ROM fit, bridle pitch / roll gain, G25).

venv/Scripts/python.exe hydraworks/figures/make_step3_figures.py
-> hydraworks/figures/F3h_*.png/.pdf
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import yaml
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra_style import (AQUA, BLUE, MAGENTA, MUTED, ORANGE, RES, TEXT, TEXT2, VIOLET, YELLOW,  # noqa: E402
                         apply, end_label, limit, save)

from awetrim.system.kite import stall_blend  # noqa: E402

ID = RES / "identification" / "billow"
ROMDIR = ID / "rom_aerostructural"
ROM = yaml.safe_load((ROMDIR / "rom_config_aerostructural.yaml").read_text())
TRACES = Path(__file__).resolve().parents[1] / "step2"
TAPE_PER_US = 1.4  # m of steering-tape half-difference per unit u_s


def rom_coefficient(name, alpha, u_p, u_s=0.0):
    p = ROM["aerodynamics"]["params"]
    values = {"alpha": alpha, "u_p": u_p, "u_s": u_s, "v_a": 22.0,
              "stall": stall_blend(alpha, p["angle_of_attack_stall"], p["width_stall"], xp=np)}
    c = np.full_like(alpha, p[f"{name}0"])
    for term in ROM["aerodynamics"]["coefficients"][name]:
        powers = term.get("vars") or {term["var"]: term["power"]}
        mono = np.ones_like(alpha)
        for var, power in powers.items():
            mono = mono * values[var] ** power
        c = c + term["coef"] * (np.abs(mono) if term.get("abs") else mono)
    return c


def theta_b_deg(u_p):
    p = ROM["aerodynamics"]["params"]
    return np.degrees(p["angle_pitch_tether_0"] + p["slope_angle_pitch_tether_depower"] * u_p)


def roll_gain(u_p, u_s):
    p = ROM["aerodynamics"]["params"]
    k = p["gain_roll_steering"] + sum(c * u_p ** (i + 1) for i, c in enumerate(p["gain_roll_steering_depower"]))
    return k + sum(c * u_p ** i for i, c in enumerate(p["gain_roll_steering_squared"])) * u_s ** 2


# ----------------------------------------------------------- sweep coverage
def fig_sweep():
    trims = pd.read_csv(ID / "sweep" / "trims.csv")
    trims["u_s"] = trims.steering_half_difference / TAPE_PER_US
    planned_dp = np.round(np.arange(1.75, 2.2501, 0.05), 3)
    planned_st = np.round(np.arange(0.025, 0.3001, 0.025), 3) / TAPE_PER_US
    stopped = {6.0: [(2.10, 0.0), (1.90, 0.025 / TAPE_PER_US), (2.10, 0.025 / TAPE_PER_US)], 5.0: []}
    fig, axs = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, wind in zip(axs, (5.0, 6.0)):
        plan = [(u, 0.0) for u in planned_dp] + [(l, u) for l in (1.90, 2.10) for u in planned_st]
        ax.scatter(*zip(*plan), s=42, facecolor="none", edgecolor=MUTED, lw=0.9, zorder=2)
        t = trims[trims.wind_speed == wind]
        ax.scatter(t.power_tape_length, t.u_s, s=42, color=BLUE, zorder=3)
        if stopped[wind]:
            ax.scatter(*zip(*stopped[wind]), s=70, marker="x", color=TEXT, lw=1.8, zorder=4)
        ax.set_title(f"{wind:.0f} m/s: {len(t)} of {len(plan)} states converged")
        ax.set_xlabel("power tape $l_{dp}$ [m]")
        ax.set_xticks(planned_dp[::2])
    axs[0].set_ylabel("steering $u_s$ [-]")
    axs[1].annotate("stuck on the period-2\nplateau (G25); the rest\nof each chain not\nreached",
                    (2.10, 0.025 / TAPE_PER_US), xytext=(2.135, 0.075), fontsize=8, color=TEXT2,
                    ha="left", arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8))
    axs[0].legend(handles=[
        Line2D([], [], ls="", marker="o", color=BLUE, label="converged anchor"),
        Line2D([], [], ls="", marker="o", mfc="none", mec=MUTED, label="planned"),
        Line2D([], [], ls="", marker="x", color=TEXT, mew=1.8, label="did not converge"),
    ], loc="center left", bbox_to_anchor=(0.74, 0.55))
    fig.suptitle("Step-3 sweep of the Hydra (Billow full, split_provided panels, KCU 12.2 m)",
                 x=0.01, ha="left", fontweight="bold", fontsize=11)
    fig.tight_layout()
    save(fig, "F3h_1_sweep_coverage")


# ------------------------------------------------------------- ROM C_L, C_D
def fig_rom_fit():
    polars = pd.read_csv(ROMDIR / "polar_samples.csv")
    polars = polars[(polars.u_s == 0) & polars.converged]
    alpha = np.radians(np.linspace(-6, 20, 300))
    stall = np.degrees(ROM["aerodynamics"]["params"]["angle_of_attack_stall"])
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4.3))
    for color, u_p in zip((BLUE, ORANGE, AQUA), (1.75, 2.00, 2.25)):
        sel = polars[np.isclose(polars.u_p, u_p)]
        for ax, name in zip(axs, ("CL", "CD")):
            ax.scatter(np.degrees(sel.alpha), sel[name], s=10, color=color, alpha=0.45, lw=0, zorder=2)
            trim = sel[sel.source == "coupled_trim"]
            ax.scatter(np.degrees(trim.alpha), trim[name], s=46, color=color, edgecolor=TEXT, lw=0.8, zorder=4)
            ax.plot(np.degrees(alpha), rom_coefficient(name, alpha, u_p), color=color, lw=1.8, zorder=3)
    for ax, name in zip(axs, ("$C_L$", "$C_D$")):
        limit(ax, stall, f"ROM stall {stall:.1f}°", axis="x")
        ax.set_xlabel("angle of attack [deg]")
        ax.set_title(f"{name}: ROM (lines) vs frozen-shape polars (dots)")
    axs[0].set_xlim(-6.5, 24)
    axs[0].legend(handles=[Line2D([], [], color=c, label=f"$l_{{dp}}$ = {u:.2f} m")
                           for c, u in zip((BLUE, ORANGE, AQUA), (1.75, 2.00, 2.25))], loc="upper left")
    axs[1].legend(handles=[
        Line2D([], [], color=TEXT2, label="ROM, $u_s$ = 0"),
        Line2D([], [], ls="", marker="o", color=TEXT2, alpha=0.5, ms=4, label="polar sample (shape frozen)"),
        Line2D([], [], ls="", marker="o", color=TEXT2, mec=TEXT, ms=7, label="coupled trim (anchor)"),
    ], loc="upper left")
    q = ROM["metadata"]["fit_quality"]
    fig.text(0.01, -0.02, f"CV RMSE: C_L {q['CL_cv_rmse']:.4f}, C_D {q['CD_cv_rmse']:.4f}; "
             "reference area 10.22 m2; 42 anchors + frozen-shape polars, 5 and 6 m/s.",
             fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "F3h_2_rom_coefficients")


# ------------------------------------------------- bridle pitch, roll gain
def fig_pitch_roll():
    trims = pd.read_csv(ROMDIR / "trim_samples.csv")
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(10.5, 4.2))
    dep = trims[trims.u_s == 0]
    u = np.linspace(1.72, 2.28, 50)
    ax.plot(u, theta_b_deg(u), color=BLUE, lw=1.8, zorder=2)
    for color, wind in ((BLUE, 5.0), (ORANGE, 6.0)):
        s = dep[dep.wind_speed == wind]
        ax.scatter(s.u_p, np.degrees(s.theta_b), s=40, color=color, zorder=3, label=f"anchors, {wind:.0f} m/s")
    rep = yaml.safe_load(ROMDIR.joinpath("identification_report.json").read_text())
    ax.set_title(f"Bridle pitch $\\theta_b(u_p)$, rms {rep['theta_b']['rms_deg']:.2f}°")
    ax.set_xlabel("power tape $l_{dp}$ [m]")
    ax.set_ylabel(r"$\theta_b$ [deg]")
    ax.legend(loc="upper left")
    st = trims[trims.u_s > 0]
    us = np.linspace(0, 0.22, 60)
    for color, u_p in ((AQUA, 1.90), (VIOLET, 2.10)):
        s = st[np.isclose(st.u_p, u_p)]
        bx.scatter(s.u_s, np.degrees(s.phi_a_w), s=36, color=color, zorder=3)
        bx.plot(us, np.degrees(roll_gain(u_p, us) * us), color=color, lw=1.8, zorder=2)
        end_label(bx, us[-1], np.degrees(roll_gain(u_p, us[-1]) * us[-1]), f"$l_{{dp}}$ {u_p:.2f} m")
    bx.axvline(0.2143, color=TEXT2, lw=0.9, ls=(0, (4, 3)), zorder=1)
    bx.annotate("ROM box 0.214", (0.2143, 0.02), xycoords=("data", "axes fraction"), xytext=(3, 0),
                textcoords="offset points", fontsize=8, color=TEXT2)
    bx.set_xlim(0, 0.27)
    bx.set_xlabel("steering $u_s$ [-]")
    bx.set_ylabel(r"roll of the lift $\phi_{a,w}$ [deg]")
    p = ROM["aerodynamics"]["params"]
    bx.set_title(f"Roll gain $k = {p['gain_roll_steering']:.3f} + {p['gain_roll_steering_depower'][0]:.3f}u_p"
                 f" {p['gain_roll_steering_squared'][0]:+.2f}u_s^2$")
    fig.text(0.01, -0.02, "Steering anchors: 5 m/s only (6 m/s steering did not converge, G25). "
             "Lines: ROM; dots: coupled trims.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "F3h_3_pitch_and_roll_gain")


# ----------------------------------------------------------------- G25
def fig_g25():
    runs = [
        ("default or regularization 1e-8, straight", "mfix_trace_w6_plateau_base_nofix.csv", MAGENTA),
        ("default, via the unsteered state", "mfix_trace_g25_ctrl_default_2step_nofix.csv", BLUE),
        ("tubes x2, straight", "mfix_trace_g25_tube2_190st_nofix.csv", AQUA),
        ("wrinkling off, straight", "mfix_trace_w6_nowrinkle_nofix.csv", YELLOW),
    ]
    fig, (ax, bx) = plt.subplots(1, 2, figsize=(11, 4.4))
    for label, f, color in runs:
        d = pd.read_csv(TRACES / f)
        d = d[d.phase == "1.90/+0.025"]
        v = d.v_tau.to_numpy()
        it = np.arange(1, len(v) + 1)
        ax.plot(it, v, color=color, lw=1.5, marker="o", ms=2.5)
        dv = np.abs(np.diff(v))
        bx.semilogy(it[1:], np.maximum(dv, 1e-6), color=color, lw=1.5)
        end_label(ax, it[-1], v[-1], label, color=TEXT, dx=5)
    ax.set_xlabel("coupled iteration")
    ax.set_ylabel(r"$v_\tau$ of the trim [m/s]")
    ax.set_title("6 m/s, $l_{dp}$ 1.90 m, steering +0.025: trim speed per iteration")
    ax.set_xlim(0, 40)
    ax.set_ylim(22.5, 25.0)
    ax.annotate("iteration 1 (cold): 30.4 m/s, off scale", (0.02, 0.97), xycoords="axes fraction",
                fontsize=8, color=TEXT2, va="top")
    bx.set_xlabel("coupled iteration")
    bx.set_ylabel(r"$|\Delta v_\tau|$ between iterations [m/s]")
    bx.set_title("Period-2 flip-flop (flat) vs convergence (falling)")
    bx.legend(handles=[Line2D([], [], color=c, label=l) for l, _, c in runs], loc="upper right", fontsize=8)
    fig.text(0.01, -0.03, "Default and regularization 1e-8 runs agree to 8e-5 m/s at every iteration (one line). "
             "Stuck runs stop at the stagnation exit.\nThe tube factor removes the flip-flop "
             "(the tip deforms less), the regularization does not; the unsteered start converges this state "
             "but the next steering step (+0.05) stalls again.", fontsize=7.5, color=MUTED)
    fig.tight_layout()
    save(fig, "F3h_4_g25_plateau")


if __name__ == "__main__":
    apply()
    fig_sweep()
    fig_rom_fit()
    fig_pitch_roll()
    fig_g25()
