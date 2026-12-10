"""3-D view of the Hydra 14m structural model with the KCU (built shape, structure.yml).

venv/Scripts/python.exe hydraworks/plot_hydra_kcu_3d.py
-> hydraworks/hydra_kcu_3d.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from mpl_toolkits.mplot3d.art3d import Line3DCollection, Poly3DCollection

from awetrim.aerostructural.coupled.awesio_structure import load_structure

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
OUT = Path(__file__).resolve().parent / "hydra_kcu_3d.png"

# Reference categorical palette, slots 1-5 in fixed order; line style as second encoding.
GROUPS = [
    # grouped by topology, not by name: b1/b2 attach at ~0.25c and join a1/a2's knots
    ("Front (power) bridle", "#2a78d6", "-", {"a1", "a2", "a3", "b1", "b2", "A1", "A2", "AI", "amain"}),
    ("Rear (steering) bridle", "#eb6834", "-", {"br1", "br2", "br3", "br4", "BR1", "BR2", "BRI"}),
    ("KCU bridle (V3, adapted)", "#1baf7a", (0, (5, 2)), {"power_line", "M"}),
    ("Depower tape", "#eda100", (0, (1, 1.2)), {"depower_tape"}),
    ("Steering tapes", "#e87ba4", (0, (3, 1, 1, 1)), {"steering_tape"}),
]
INK, MUTED, CANOPY = "#2b2b2b", "#6b6b66", "#d9d8d2"

s = load_structure(ROOT / "data" / "GENETRIX-HYDRA-14M" / "structure.yml")
doc = s.document
P = {row[0]: np.asarray(row[3], float) for row in doc["points"]["data"]}
faces = [[P[n] for n in row[2]] for row in doc["canopy_faces"]["data"]]
tubes = [(P[str(t["nodes"][0])], P[str(t["nodes"][1])], t["diameter"]) for t in s.tubes]
lines = {g[0]: [] for g in GROUPS}
for seg in s.segments:
    for name, *_rest, members in GROUPS:
        if seg["line"] in members:
            lines[name].append((P[seg["points"][0]], P[seg["points"][1]]))
unassigned = {seg["line"] for seg in s.segments} - set().union(*(g[3] for g in GROUPS))
if unassigned:
    raise SystemExit(f"bridle lines in no group: {sorted(unassigned)}")
kcu = P[str(s.kcu)]

# centre chord (LE / TE at the y ~ 0 station) for the annotation
le = np.array([P[str(i)] for i in s.leading_edge])
mid = le[np.argmin(np.abs(le[:, 1]))]


def draw(ax, proj=None):
    """proj None = 3-D axes; else a pair of coordinate indices for a 2-D projection."""
    if proj is None:
        ax.add_collection3d(Poly3DCollection(faces, facecolor=CANOPY, edgecolor="#bdbcb5",
                                             linewidths=0.2, alpha=0.9))
        for a, b, d in tubes:
            ax.plot(*zip(a, b), color=INK, lw=1.2 + 15 * d, solid_capstyle="round")
        for name, color, ls, _m in GROUPS:
            if lines[name]:
                ax.add_collection3d(Line3DCollection(lines[name], colors=color, linewidths=1.3,
                                                     linestyles=[ls]))
        ax.scatter(*kcu, s=90, marker="s", color=INK, depthshade=False, zorder=10)
        return
    i, j = proj
    for f in faces:
        f = np.asarray(f)
        ax.fill(f[:, i], f[:, j], color=CANOPY, ec="#bdbcb5", lw=0.2, zorder=1)
    for a, b, d in tubes:
        ax.plot([a[i], b[i]], [a[j], b[j]], color=INK, lw=1.2 + 15 * d, zorder=3,
                solid_capstyle="round")
    for name, color, ls, _m in GROUPS:
        for a, b in lines[name]:
            ax.plot([a[i], b[i]], [a[j], b[j]], color=color, ls=ls, lw=1.3, zorder=2)
    ax.plot(kcu[i], kcu[j], "s", ms=9, color=INK, zorder=5)


fig = plt.figure(figsize=(14, 6.6), facecolor="white")
gs = fig.add_gridspec(1, 3, width_ratios=[1.35, 1.0, 0.42])
ax3 = fig.add_subplot(gs[0], projection="3d")
draw(ax3)
allp = np.array(list(P.values()))
lo, hi = allp.min(0), allp.max(0)
ax3.set_box_aspect(hi - lo, zoom=1.03)
ax3.set_xlim(lo[0], hi[0]); ax3.set_ylim(lo[1], hi[1]); ax3.set_zlim(lo[2], hi[2])
ax3.view_init(elev=16, azim=-125)
ax3.set_axis_off()
ax3.set_title("Isometric", color=INK, fontsize=11, loc="left")

for k, (title, proj, xlabel) in enumerate(
    (("Front", (1, 2), "y [m]"), ("Side", (0, 2), "x [m]")), start=2
):
    ax = fig.add_subplot(gs[k - 1])
    draw(ax, proj)
    ax.set_aspect("equal")
    ax.set_title(title, color=INK, fontsize=11, loc="left")
    ax.set_xlabel(xlabel, color=MUTED); ax.set_ylabel("z [m]", color=MUTED)
    ax.tick_params(colors=MUTED, labelsize=8)
    for sp in ax.spines.values():
        sp.set_color("#d0cfc8")
    ax.grid(color="#eeede8", lw=0.6); ax.set_axisbelow(True)
    ax.annotate("KCU", (kcu[proj[0]], kcu[proj[1]]), xytext=(8, -4),
                textcoords="offset points", color=INK, fontsize=9)

side = fig.axes[2]
xd = lo[0] - 0.3
side.annotate("", xy=(xd, mid[2]), xytext=(xd, kcu[2]),
              arrowprops=dict(arrowstyle="<->", color=MUTED, lw=0.9, shrinkA=0, shrinkB=0))
side.plot([xd - 0.08, mid[0]], [mid[2], mid[2]], color=MUTED, lw=0.6, ls=":")
side.plot([xd - 0.08, kcu[0]], [kcu[2], kcu[2]], color=MUTED, lw=0.6, ls=":")
side.text(xd - 0.1, 0.5 * (mid[2] + kcu[2]), f"{mid[2] - kcu[2]:.2f} m, KCU to centre chord",
          rotation=90, ha="right", va="center", color=MUTED, fontsize=9)
side.set_xlim(xd - 0.5, hi[0] + 0.2)

handles = [Line2D([], [], color=c, ls=ls, lw=2, label=n) for n, c, ls, _m in GROUPS]
handles += [Line2D([], [], color=INK, lw=2.5, label="Inflatable tubes (LE + struts)"),
            Line2D([], [], color=INK, marker="s", ls="", ms=8, label="KCU")]
fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, fontsize=9,
           labelcolor=INK)
fig.suptitle("Genetrix Hydra 14m: structural model with the KCU (built shape)",
             x=0.01, ha="left", color=INK, fontsize=13)
fig.text(0.01, 0.905, "SurfPlan geometry -> SurfplanAdapter -> awesIO structure.yml; "
         "KCU placed relative to the centre chord as on the LEI V3, V3 KCU bridle adapted",
         color=MUTED, fontsize=9)
fig.subplots_adjust(left=0.01, right=0.985, top=0.86, bottom=0.13, wspace=0.18)
fig.savefig(OUT, dpi=180)
print(OUT)
