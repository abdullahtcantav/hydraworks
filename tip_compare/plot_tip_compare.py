"""Outermost bay of the V3 and the Hydra, drawn in the bay's own plane: where the bridle lines attach.

venv/Scripts/python.exe hydraworks/tip_compare/plot_tip_compare.py -> tip_compare.png
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

from awetrim.aerostructural.coupled.awesio_structure import load_structure
from awetrim.aerostructural.wireframe.reduce_fem import _ribs

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
OUT = Path(__file__).resolve().parent / "tip_compare.png"
FRONT, REAR, INK, MUTED, CANOPY, EDGE = "#2a78d6", "#eb6834", "#2b2b2b", "#6b6b66", "#ecebe6", "#c9c8c1"
KITES = [
    ("LEI V3", "data/LEI-V3-KITE/structure.yml",
     {"a5_equiv": "a5", "br_5_equiv": "br5", "a4_b4": "a4", "br_4": "br4"}),
    ("Genetrix Hydra", "data/GENETRIX-HYDRA-14M-KCU12/structure.yml",
     {"br4": "br4", "a3": "a3", "br3": "br3"}),
]


def panel(ax, title, path, labels):
    s = load_structure(ROOT / path)
    P = np.asarray(s.positions, float)
    idx = {n: i for i, n in enumerate(s.names)}
    ribs = _ribs(s, P)
    tip, strut = ribs[0]["nodes"], ribs[1]["nodes"]
    # basis in the bay's plane: chord of the outer strut, and outboard toward the tip LE
    o = P[strut[0]]
    e1 = P[strut[-1]] - o; e1 /= np.linalg.norm(e1)
    e2 = P[tip[0]] - o; e2 -= e1 * (e2 @ e1); e2 /= np.linalg.norm(e2)
    xy = lambda p: np.array([(p - o) @ e1, (p - o) @ e2])
    y_cut = P[strut[0]][1] - 0.25
    region = lambda i: P[i][1] > y_cut
    for row in s.document["canopy_faces"]["data"]:
        if all(region(idx[n]) for n in row[2]):
            ax.add_patch(Polygon([xy(P[idx[n]]) for n in row[2]], fc=CANOPY, ec=EDGE, lw=0.4))
    for t in s.tubes:
        a, b = t["nodes"]
        if region(a) and region(b):
            ax.plot(*np.array([xy(P[a]), xy(P[b])]).T, color=INK, lw=1.0 + 14 * t["diameter"],
                    solid_capstyle="round", zorder=3)
    wing = set(s.leading_edge) | set(s.trailing_edge) | {n for r in ribs for n in r["nodes"]}
    attachments = {}
    for seg in s.segments:
        if seg["line"] not in labels:
            continue
        a, b = (idx[p] for p in seg["points"])
        w = a if a in wing else b if b in wing else None
        if w is None or not region(w):
            continue
        attachments.setdefault(seg["line"], []).append(w)
    shown = {}
    for line, nodes in attachments.items():
        name = labels[line]
        color = REAR if name.startswith("br") else FRONT
        for w in nodes:  # every attachment point of the line (V3 a4 has two)
            ax.scatter(*xy(P[w]), s=70, color=color, ec="white", lw=1.2, zorder=6)
        w = min(nodes, key=lambda n: xy(P[n])[0])  # label at the front-most one
        shown[line] = w
        p = xy(P[w])
        off = (-0.12, 0.07) if color == FRONT else (0.05, 0.05)
        ax.annotate(name, p, p + np.array(off), color=INK, fontsize=11, fontweight="bold",
                    ha="right" if color == FRONT else "left", zorder=7)
    # corners of the bay
    for name, n, dy, ha in (("tip LE", tip[0], 0.09, "center"), ("tip TE", tip[-1], 0.09, "right"),
                            ("strut LE", strut[0], -0.17, "left"), ("strut TE", strut[-1], -0.17, "center")):
        p = xy(P[n])
        ax.annotate(name, p, p + np.array([0.0 if ha == "center" else (-0.04 if ha == "right" else 0.03), dy]),
                    color=MUTED, fontsize=9, ha=ha)
    outboard_front = [w for l, w in shown.items()
                      if not labels[l].startswith("br") and np.linalg.norm(P[w] - P[strut[0]]) > 0.15]
    if outboard_front:
        p = xy(P[outboard_front[0]])
        ax.annotate("holds the LE between\nthe outer strut and the tip", p, p + np.array([0.25, -0.3]),
                    color=INK, fontsize=9, ha="left", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=6))
    else:
        p = xy(P[tip[0]])
        ax.scatter(*p, s=150, facecolor="none", ec=INK, lw=1.4, ls=(0, (2, 1.5)), zorder=6)
        ax.annotate("no front line between\nthe outer strut and the tip", p, p + np.array([-0.45, -0.05]),
                    color=INK, fontsize=9, ha="right", va="center",
                    arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=8))
    chord = np.linalg.norm(P[tip[-1]] - P[tip[0]])
    ax.set_title(f"{title}   (tip rib chord {chord:.2f} m)", fontsize=12, color=INK, loc="left")
    ax.set_aspect("equal"); ax.axis("off")
    ax.margins(0.12)
    ax.set_xlabel("chord")


fig, axes = plt.subplots(1, 2, figsize=(12, 5.4), facecolor="white")
for ax, kite in zip(axes, KITES):
    panel(ax, *kite)
fig.legend(handles=[
    Line2D([], [], ls="", marker="o", ms=8, color=FRONT, mec="white", label="front bridle line attachment"),
    Line2D([], [], ls="", marker="o", ms=8, color=REAR, mec="white", label="rear bridle line attachment"),
    Line2D([], [], color=INK, lw=2.5, label="inflated tubes (LE, tip, outer strut)"),
], loc="lower center", ncol=3, frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.06))
fig.text(0.01, 0.955, "Right wing tip, from the outer strut outward, drawn in the plane of that bay "
         "(LE at the left, TE at the right, tip at the top)", color=MUTED, fontsize=10)
fig.text(0.01, 0.015, "From each kite's structure.yml. V3 a5 is the file's equivalent leg (0.5 a5 + a5_e): "
         "the real a5 fork may attach at more than one point near there.\nHydra lines as in SurfPlan's bridle table "
         "(br4: tip rib, 97 % chord; a3: outer strut, 4 %).", color=MUTED, fontsize=8)
fig.subplots_adjust(left=0.02, right=0.98, top=0.86, bottom=0.16, wspace=0.08)
fig.savefig(OUT, dpi=160)
print(OUT)
