"""Interactive 3-D view of the external (aerodynamic) loads of a Billow result, node by node.

    venv/Scripts/python.exe hydraworks/aero_load_view.py RESULT_DIR [RESULT_DIR ...] [--it N]

Reads the case folder (case.json, sim_output.h5: tracking/positions and tracking/f_ext per coupled
iteration) and writes RESULT_DIR/aero_loads.html (plotly, embedded: opens offline):
  - the canopy (triangles), tubes and bridle lines of the chosen iteration (default: the last), and the
    built shape (iteration 0) as a faint outline;
  - one arrow per wing node: the external load on it (aero force mapped by aero2struc), coloured by
    magnitude; toggles for its spanwise component (blue: outboard, red: inboard), the bridle-line
    loads, and the built shape.
f_ext is everything applied to the structure: aero on the wing nodes, line drag on the bridle nodes,
the KCU drag on the KCU, gravity when on. The KCU is the fixed node (its load goes to the tether).
"""
import argparse
import json
from pathlib import Path

import h5py
import numpy as np
import plotly.graph_objects as go


def wing_frame(P, wing, kcu):
    """span, up (KCU -> wing), chord unit vectors from the wing nodes."""
    up = P[wing].mean(0) - P[kcu]
    up /= np.linalg.norm(up)
    X = P[wing] - P[wing].mean(0)
    X -= np.outer(X @ up, up)
    span = np.linalg.svd(X, full_matrices=False)[2][0]
    if span[1] < 0:                                           # SVD sign is arbitrary: +span ~ +y
        span = -span
    return span, up, np.cross(span, up)


def rigid_fit(A, B):
    """A rigidly moved onto B (Kabsch, least squares): the built shape without the attitude change."""
    a0, b0 = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((A - a0).T @ (B - b0))
    D = np.diag([1.0, 1.0, np.sign(np.linalg.det(Vt.T @ U.T))])
    R = Vt.T @ D @ U.T
    return lambda X: (X - a0) @ R.T + b0


def lines(P, pairs):
    xyz = []
    for a, b in pairs:
        xyz += [P[a], P[b], [np.nan] * 3]
    return np.array(xyz) if xyz else np.zeros((0, 3))


def arrows(P, F, idx, scale):
    xyz = []
    for i in idx:
        xyz += [P[i], P[i] + scale * F[i], [np.nan] * 3]
    return np.array(xyz)


def view(folder: Path, it=None):
    c = json.loads((folder / "case.json").read_text())
    with h5py.File(folder / "sim_output.h5") as h:
        rn = h["tracking/residual_norm"][:]
        n = int(np.flatnonzero(rn).max()) + 1
        k = n - 1 if it is None else min(it, n - 1)
        P, F, P0 = h["tracking/positions"][k], h["tracking/f_ext"][k], h["tracking/positions"][0]
    tri = np.asarray(c["triangles"])
    wing = np.unique(tri.ravel())
    kcu = c["fixed"][0]
    bridle = np.setdiff1d(np.unique(np.asarray(c["connectivity"]).ravel()), np.append(wing, kcu))
    span, up, chord = wing_frame(P, wing, kcu)
    P0 = rigid_fit(P0[wing], P[wing])(P0)                     # built shape, attitude removed
    s = (P - P[wing].mean(0)) @ span
    mag = np.linalg.norm(F, axis=1)
    L = np.ptp(P[wing] @ span)                                # projected span
    scale = 0.25 * L / mag[wing].max()                        # longest wing arrow = 25 % of the span
    fs = F @ span                                             # spanwise component
    outboard = np.sign(s) * fs > 0

    fig = go.Figure()
    fig.add_trace(go.Mesh3d(x=P[:, 0], y=P[:, 1], z=P[:, 2], i=tri[:, 0], j=tri[:, 1], k=tri[:, 2],
                            color="#c9c7c1", opacity=0.55, name="canopy", hoverinfo="skip",
                            showlegend=True))
    t = lines(P, c["tubes"])
    fig.add_trace(go.Scatter3d(x=t[:, 0], y=t[:, 1], z=t[:, 2], mode="lines", name="tubes",
                               line=dict(color="#2b2b2b", width=6), hoverinfo="skip"))
    b = lines(P, c["connectivity"])
    fig.add_trace(go.Scatter3d(x=b[:, 0], y=b[:, 1], z=b[:, 2], mode="lines", name="bridle lines",
                               line=dict(color="#8a8a8a", width=2), hoverinfo="skip"))
    t0 = lines(P0, c["tubes"])
    fig.add_trace(go.Scatter3d(x=t0[:, 0], y=t0[:, 1], z=t0[:, 2], mode="lines", name="built shape (it. 0, rigidly aligned)",
                               line=dict(color="#e0a500", width=3, dash="dot"), hoverinfo="skip",
                               visible="legendonly"))
    # total load per wing node: one arrow trace + a marker at the node carrying the hover text
    a = arrows(P, F, wing, scale)
    fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", name="load on wing nodes",
                               line=dict(color="#2a78d6", width=4), hoverinfo="skip"))
    hover = [f"node {i}<br>|F| {mag[i]:.1f} N<br>spanwise {fs[i]:+.1f} N "
             f"({'outboard' if outboard[i] else 'inboard'})<br>up {F[i] @ up:+.1f} N, chordwise {F[i] @ chord:+.1f} N"
             f"<br>span station {s[i] / (L / 2):+.2f}" for i in wing]
    fig.add_trace(go.Scatter3d(x=P[wing, 0], y=P[wing, 1], z=P[wing, 2], mode="markers", name="wing nodes (hover)",
                               marker=dict(size=3, color=mag[wing], colorscale="Blues", cmin=0,
                                           colorbar=dict(title="|F| [N]", len=0.5)),
                               text=hover, hoverinfo="text"))
    for sel, name, col in ((wing[outboard[wing]], "spanwise part: outboard", "#2a78d6"),
                           (wing[~outboard[wing]], "spanwise part: inboard", "#e34948")):
        Fs = np.outer(fs, span)
        a = arrows(P, Fs, sel, scale)
        fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", name=name,
                                   line=dict(color=col, width=5), hoverinfo="skip", visible="legendonly"))
    if len(bridle):
        a = arrows(P, F, bridle, scale * 4)
        fig.add_trace(go.Scatter3d(x=a[:, 0], y=a[:, 1], z=a[:, 2], mode="lines", name="load on bridle nodes (x4)",
                                   line=dict(color="#1baf7a", width=3), hoverinfo="skip", visible="legendonly"))
    tot = F.sum(0)
    fs_side = np.sign(s[wing]) * fs[wing]
    tip = np.abs(s[wing]) / (L / 2) >= 0.9
    title = (f"{folder.parent.name} / {folder.name}<br><sup>iteration {k} of {n - 1}; sum of loads {np.linalg.norm(tot):.0f} N; "
             f"outer 10 % of the span: {mag[wing][tip].sum():.0f} N, spanwise {fs_side[tip].sum():+.0f} N (+ = outboard); "
             f"arrows: {scale * 1000:.1f} mm per N</sup>")
    fig.update_layout(title=title, scene=dict(aspectmode="data", xaxis_title="x", yaxis_title="y", zaxis_title="z"),
                      legend=dict(itemsizing="constant"), margin=dict(l=0, r=0, t=70, b=0))
    out = folder / "aero_loads.html"
    fig.write_html(out, include_plotlyjs=True)
    print(f"wrote {out} (it. {k}, {len(wing)} wing nodes, outer 10 %: {mag[wing][tip].sum():.0f} N, "
          f"spanwise {fs_side[tip].sum():+.0f} N)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+", type=Path)
    ap.add_argument("--it", type=int, default=None)
    args = ap.parse_args()
    for f in args.folders:
        for d in ([f] if (f / "case.json").exists() else sorted(p.parent for p in f.glob("*/case.json"))):
            view(d, args.it)
