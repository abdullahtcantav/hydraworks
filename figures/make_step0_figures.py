"""Step-0 figure: the Hydra's SurfPlan wing (translucent) with the exported airfoil profiles.

    venv/Scripts/python.exe hydraworks/figures/make_step0_figures.py
    -> hydraworks/figures/F0h_surfplan_export.png/.pdf

Inputs: the SurfPlan 3d-coordinates export (<kite>_3d.txt) and the XFLR5 profiles prof_1..prof_12.dat
in the working folder. SurfplanAdapter reads the rib positions (LE, TE, up vector VUP, profile id);
each profile is placed on its rib (x along LE -> TE, y along VUP, both scaled by the chord) and
the surface is lofted between neighbouring ribs. Nothing is fitted: this is the design as exported.
"""
import sys
import tempfile
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.transforms import Bbox
from mpl_toolkits.mplot3d.art3d import Poly3DCollection
from SurfplanAdapter.process_wing import main_process_wing

FIG_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(FIG_DIR))
import hydra_style as style  # noqa: E402

WORK = FIG_DIR.parent
TXT = WORK / "Genetrix Hydra 14m V1.5.2 (Bridle tekenen)_3d.txt"
N_HALF = 60  # points per profile half (upper / lower) after resampling


def read_profile(i):
    return np.loadtxt(WORK / f"prof_{i}.dat", skiprows=1)


def resample(pts, n):
    """n points evenly spaced in arc length along a polyline."""
    s = np.r_[0.0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
    t = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))  # denser at both ends (TE, LE)
    return np.column_stack([np.interp(t * s[-1], s, pts[:, k]) for k in range(2)])


def profile_2d(i):
    """Profile as (2 N_HALF - 1) points: TE -> upper -> LE -> lower -> TE."""
    p = read_profile(i)
    le = int(np.argmin(p[:, 0]))
    upper, lower = resample(p[: le + 1], N_HALF), resample(p[le:], N_HALF)
    return np.vstack([upper, lower[1:]])


def place(rib, xy):
    le, te, vup = (np.asarray(rib[k], float) for k in ("LE", "TE", "VUP"))
    chord_vec = te - le
    c = np.linalg.norm(chord_vec)
    ex = chord_vec / c
    ez = vup - np.dot(vup, ex) * ex
    ez /= np.linalg.norm(ez)
    return le + c * (xy[:, :1] * ex + xy[:, 1:] * ez)


style.apply()
with tempfile.TemporaryDirectory() as tmp:  # the adapter's own profile copies are not needed here
    ribs = main_process_wing.main(TXT, profile_load_dir=WORK, profile_save_dir=Path(tmp), is_make_plots=False)
sections = [place(r, profile_2d(r["airfoil_id"])) for r in ribs]

fig = plt.figure(figsize=(10, 4.2))
ax = fig.add_axes([-0.04, -0.12, 0.66, 1.24], projection="3d")
quads = []
for a, b in zip(sections[:-1], sections[1:]):
    for j in range(len(a) - 1):
        quads.append([a[j], a[j + 1], b[j + 1], b[j]])
ax.add_collection3d(Poly3DCollection(quads, facecolor=style.RAMP[0], edgecolor="none", alpha=0.18))
for r, sec in zip(ribs, sections):
    ax.plot(*sec.T, color=style.ORANGE if r["is_strut"] else style.RAMP[4], lw=1.1)
ax.plot(*np.array([r["LE"] for r in ribs]).T, color=style.TEXT2, lw=0.8)
ax.plot(*np.array([r["TE"] for r in ribs]).T, color=style.TEXT2, lw=0.8)

pts = np.vstack(sections)
span = pts.max(axis=0) - pts.min(axis=0)
mid = 0.5 * (pts.max(axis=0) + pts.min(axis=0))
for setlim, m, s in zip((ax.set_xlim, ax.set_ylim, ax.set_zlim), mid, span):
    setlim(m - 0.5 * s, m + 0.5 * s)
ax.set_box_aspect(span, zoom=1.35)
ax.view_init(elev=24, azim=-128)
ax.set_axis_off()
fig.text(0.02, 0.84,"SurfPlan design: 24 ribs with their profiles (orange: the 6 strut ribs)",
         fontsize=10.5, fontweight="bold")

ax2 = fig.add_axes([0.62, 0.30, 0.36, 0.42])
ids = sorted({r["airfoil_id"] for r in ribs})
cmap = plt.matplotlib.colors.LinearSegmentedColormap.from_list("ramp", style.RAMP[1:])
for k, i in enumerate(ids):
    p = read_profile(i)
    ax2.plot(p[:, 0], p[:, 1], color=cmap(k / (len(ids) - 1)), lw=1.0)
ax2.set_xlim(-0.08, 1.05)
ax2.set_ylim(-0.19, 0.13)
ax2.set_aspect("equal", adjustable="box")
ax2.set(xlabel="x / c [-]", ylabel="y / c [-]")
ax2.set_title(f"Exported profiles prof_{ids[0]} ... prof_{ids[-1]}.dat")
ax2.annotate(f"prof_{ids[0]} (centre)", (0.07, -0.045), xytext=(-0.05, -0.165), fontsize=8,
             color=cmap(0.0), arrowprops=dict(arrowstyle="-", color=cmap(0.0), lw=0.8))
ax2.annotate(f"prof_{ids[-1]} (tip)", (0.30, -0.08), xytext=(0.40, -0.165), fontsize=8,
             color=cmap(1.0), arrowprops=dict(arrowstyle="-", color=cmap(1.0), lw=0.8))

for ext in ("png", "pdf"):
    fig.savefig(FIG_DIR / f"F0h_surfplan_export.{ext}", dpi=220,
                bbox_inches=Bbox([[0.0, -0.45], [10.0, 3.75]]))  # inches; the 3-D box overhangs the page
print("wrote", FIG_DIR / "F0h_surfplan_export.png")
