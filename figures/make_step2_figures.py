"""Step-2 figure of the Hydra report: the outer bay of the V3 and the Hydra, where the bridle attaches.

F2h_tip_bridle_v3_vs_hydra: each kite's right outer bay (outer strut to tip) drawn in the
bay's own plane at the SAME scale, from its structure.yml. Front / rear bridle attachments,
the inflated tubes (line width ~ tube diameter) and the longest stretch of leading edge
without a front bridle line, measured along the LE tube. Report version of
tip_compare/plot_tip_compare.py.

    python make_step2_figures.py
"""

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon

sys.path.insert(0, str(Path(__file__).resolve().parent))
from hydra_style import BLUE, GRID, MUTED, ORANGE, ROOT, SURFACE, TEXT, TEXT2, YELLOW, apply, save  # noqa: E402

from awetrim.aerostructural.coupled.awesio_structure import load_structure  # noqa: E402
from awetrim.aerostructural.wireframe.reduce_fem import _ribs  # noqa: E402

CANOPY, EDGE = "#eeede8", "#cfcec7"
CUT = 0.30  # show this much of the next bay inboard of the outer strut [m]
KITES = [  # title, structure, {line: label}, label offsets (points) per label
    ("(a) LEI-V3", "data/LEI-V3-KITE/structure.yml",
     {"a5_equiv": "a5", "a4_b4": "a4", "br_5_equiv": "br5", "br_4": "br4"}),
    ("(b) Genetrix Hydra 14 m", "data/GENETRIX-HYDRA-14M-KCU12/structure.yml",
     {"a3": "a3", "br4": "br4", "br3": "br3"}),
]


def bay(path, labels):
    """The outer bay in its own plane: canopy faces, tubes, attachments, LE path (all in metres)."""
    s = load_structure(ROOT / path)
    P = np.asarray(s.positions, float)
    idx = {n: i for i, n in enumerate(s.names)}
    ribs = _ribs(s, P)
    tip, strut = ribs[0]["nodes"], ribs[1]["nodes"]
    o = P[strut[0]]
    e1 = P[strut[-1]] - o
    e1 /= np.linalg.norm(e1)
    e2 = P[tip[0]] - o
    e2 -= e1 * (e2 @ e1)
    e2 /= np.linalg.norm(e2)
    xy = {i: np.array([(P[i] - o) @ e1, (P[i] - o) @ e2]) for i in range(len(P))}
    keep = {i for i in xy if xy[i][1] > -CUT and P[i][1] > 0}

    faces = [[xy[idx[n]] for n in row[2]] for row in s.document["canopy_faces"]["data"]
             if all(idx[n] in keep for n in row[2])]
    tubes = [(xy[a], xy[b], t["diameter"]) for t in s.tubes for a, b in [t["nodes"]] if a in keep and b in keep]

    wing = set(s.leading_edge) | set(s.trailing_edge) | {n for r in ribs for n in r["nodes"]}
    att = {}
    for seg in s.segments:
        if seg["line"] in labels:
            a, b = (idx[p] for p in seg["points"])
            w = a if a in wing else b if b in wing else None
            if w is not None and w in keep:
                att.setdefault(labels[seg["line"]], set()).add(w)

    # LE tube from the outer strut to the tip; the longest stretch without a front attachment
    le = list(s.leading_edge)
    path_le = le[le.index(tip[0]):le.index(strut[0]) + 1][::-1]  # strut LE -> tip LE
    front = {w for name, ws in att.items() if not name.startswith("br") for w in ws}
    on_le = [k for k, n in enumerate(path_le) if n in front or np.linalg.norm(P[n] - P[strut[0]]) < 0.15]
    stops = sorted(set(on_le) | {0, len(path_le) - 1})
    seg_len = lambda a, b: sum(np.linalg.norm(P[path_le[k + 1]] - P[path_le[k]]) for k in range(a, b))
    free = max(zip(stops[:-1], stops[1:]), key=lambda ab: seg_len(*ab))
    return dict(faces=faces, tubes=tubes, att=att, xy=xy, tip=tip, strut=strut,
                free=[xy[path_le[k]] for k in range(free[0], free[1] + 1)], free_len=seg_len(*free),
                le_len=seg_len(0, len(path_le) - 1), tip_chord=np.linalg.norm(P[tip[-1]] - P[tip[0]]))


def draw(ax, title, b):
    for f in b["faces"]:
        ax.add_patch(Polygon(f, fc=CANOPY, ec=EDGE, lw=0.4, zorder=1))
    fr = np.array(b["free"])
    ax.plot(*fr.T, color=YELLOW, lw=11, alpha=0.45, solid_capstyle="round", zorder=2)
    for p, q, d in b["tubes"]:
        ax.plot(*np.array([p, q]).T, color=TEXT, lw=1.0 + 14 * d, solid_capstyle="round", zorder=3)
    for name, ws in b["att"].items():
        col = ORANGE if name.startswith("br") else BLUE
        pts = np.array([b["xy"][w] for w in ws])
        ax.scatter(*pts.T, s=70, color=col, ec=SURFACE, lw=1.2, zorder=6)
        p = pts[np.argmin(pts[:, 0])]
        front = col == BLUE
        ax.annotate(name, p, xytext=(-9, 7) if front else (8, 7), textcoords="offset points",
                    ha="right" if front else "left", fontsize=11, fontweight="bold", color=TEXT, zorder=7)
    xy, tip, strut = b["xy"], b["tip"], b["strut"]
    for name, n, off, ha in (("tip LE", tip[0], (0, 10), "center"), ("tip TE", tip[-1], (-6, -18), "right"),
                             ("outer strut LE", strut[0], (4, -16), "left"),
                             ("outer strut TE", strut[-1], (-6, -16), "right")):
        ax.annotate(name, xy[n], xytext=off, textcoords="offset points", ha=ha, fontsize=9, color=TEXT2)
    mid = fr[len(fr) // 2]
    centre = np.vstack(b["faces"]).mean(0) + [-0.12, -0.04]
    ax.annotate(f"leading edge without\na front line: {b['free_len']:.2f} m\n(LE strut to tip "
                f"{b['le_len']:.2f} m)", mid, xytext=centre, textcoords="data", fontsize=9, color=TEXT,
                ha="left", va="center", zorder=8,
                arrowprops=dict(arrowstyle="-", color=MUTED, lw=0.8, shrinkB=6),
                bbox=dict(boxstyle="square,pad=0.2", fc=CANOPY, ec="none"))
    ax.set_title(f"{title}   tip rib chord {b['tip_chord']:.2f} m", loc="left")
    ax.set_aspect("equal")
    ax.axis("off")


def fig_tip_bridle():
    bays = [(title, bay(path, labels)) for title, path, labels in KITES]
    allp = np.vstack([np.vstack(f) for _, b in bays for f in b["faces"]])
    lo, hi = allp.min(0) - [0.25, 0.14], allp.max(0) + [0.25, 0.14]
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.0))
    for ax, (title, b) in zip(axes, bays):
        draw(ax, title, b)
        ax.set_xlim(lo[0], hi[0])
        ax.set_ylim(lo[1], hi[1])
    x0, y0 = hi[0] - 0.6, hi[1] - 0.08  # scale bar, same scale in both panels
    axes[1].plot([x0, x0 + 0.5], [y0, y0], color=TEXT, lw=2, solid_capstyle="butt")
    axes[1].annotate("0.5 m", (x0 + 0.25, y0), xytext=(0, 4), textcoords="offset points", ha="center",
                     fontsize=9, color=TEXT)
    fig.legend(handles=[
        Line2D([], [], ls="", marker="o", ms=8, color=BLUE, mec=SURFACE, label="front bridle line attachment"),
        Line2D([], [], ls="", marker="o", ms=8, color=ORANGE, mec=SURFACE, label="rear bridle line attachment"),
        Line2D([], [], color=TEXT, lw=2.5, label="inflated tubes (width ~ diameter)"),
        Line2D([], [], color=YELLOW, lw=8, alpha=0.45, label="longest LE stretch without a front line"),
    ], loc="lower center", ncol=4, frameon=False, fontsize=9, bbox_to_anchor=(0.5, -0.04))
    fig.subplots_adjust(left=0.01, right=0.99, top=0.9, bottom=0.08, wspace=0.04)
    save(fig, "F2h_tip_bridle_v3_vs_hydra")
    for title, b in bays:
        print(f"{title}: free LE {b['free_len']:.3f} m of {b['le_len']:.3f} m, tip chord {b['tip_chord']:.3f} m")


if __name__ == "__main__":
    apply()
    fig_tip_bridle()
