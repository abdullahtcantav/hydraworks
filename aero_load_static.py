"""Static check of aero_load_view.py: front and top view of the +y half, node loads as arrows.

    venv/Scripts/python.exe hydraworks/aero_load_static.py RESULT_DIR [LABEL] [RESULT_DIR LABEL ...]
"""
import json
import sys
from pathlib import Path

import h5py
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir()) / "hydraworks" / "figures"))
sys.path.insert(0, str(HERE))
import style  # noqa: E402
from aero_load_view import rigid_fit, wing_frame  # noqa: E402

style.apply()
args = sys.argv[1:]
pairs = [(Path(args[i]), args[i + 1]) for i in range(0, len(args), 2)]
fig, ax = plt.subplots(len(pairs), 2, figsize=(12, 4.2 * len(pairs)), squeeze=False)
for r, (folder, label) in enumerate(pairs):
    if not (folder / "case.json").exists():
        folder = next(folder.glob("*/case.json")).parent
    c = json.loads((folder / "case.json").read_text())
    with h5py.File(folder / "sim_output.h5") as h:
        n = int(np.flatnonzero(h["tracking/residual_norm"][:]).max()) + 1
        P, F, P0 = h["tracking/positions"][n - 1], h["tracking/f_ext"][n - 1], h["tracking/positions"][0]
    tri = np.asarray(c["triangles"]); wing = np.unique(tri.ravel()); kcu = c["fixed"][0]
    span, up, chord = wing_frame(P, wing, kcu)
    P0 = rigid_fit(P0[wing], P[wing])(P0)          # built shape without the attitude change
    o = P[wing].mean(0)
    q = lambda X: np.c_[(X - o) @ span, (X - o) @ up, (X - o) @ chord]
    Q, Q0, G = q(P), q(P0), np.c_[F @ span, F @ up, F @ chord]
    side = wing[Q[wing, 0] > 0]
    sc = 0.6 / np.linalg.norm(F[wing], axis=1).max()
    for j, (a, b, xl, yl, t) in enumerate(((0, 1, "span [m]", "up [m]", "front view"),
                                           (0, 2, "span [m]", "chord [m] (TE +)", "top view"))):
        A = ax[r, j]
        for e in c["tubes"]:
            A.plot(Q0[e, a], Q0[e, b], color=style.GRID, lw=2.5, zorder=1)
            A.plot(Q[e, a], Q[e, b], color=style.TEXT2, lw=1.5, zorder=2)
        A.quiver(Q[side, a], Q[side, b], G[side, a] * sc, G[side, b] * sc, angles="xy", scale_units="xy",
                 scale=1, color=style.BLUE, width=0.003, zorder=3)
        A.set(xlabel=xl, ylabel=yl, title=f"{label}: {t}", aspect="equal")
        A.set_xlim(0, Q[wing, 0].max() + 0.8)
    print(f"{label}: arrows {sc * 1000:.1f} mm per N")
ax[0, 0].plot([], [], color=style.GRID, lw=2.5, label="built tubes")
ax[0, 0].plot([], [], color=style.TEXT2, lw=1.5, label="deformed tubes")
ax[0, 0].legend(loc="lower left", fontsize=8)
fig.tight_layout()
out = HERE / "figures" / "F_hydra_aero_loads_tip.png"
fig.savefig(out, dpi=170, bbox_inches="tight")
print("wrote", out)
