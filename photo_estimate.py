"""KCU distance of the flying Hydra from photos hydra1-4.jpg, against the model.

In each photo: the two wing tips (extremes of the red/dark wing pixels along the span), the KCU
(dark blob) and the wing point farthest from the KCU (the top of the arch). Ratios to the image
span need no scale; the ARCH depth (top - tip line) is a yardstick along the same axis as the
KCU distance, so dividing by it cancels a camera that looks at the KCU axis at an angle:

    d_KCU = (KCU -> tip line) / (arch depth) x arch depth of the model [m]

Run from the repo root: venv/Scripts/python.exe hydraworks/photo_estimate.py
"""
from pathlib import Path

import numpy as np
from PIL import Image

from awetrim.aerostructural.coupled.awesio_structure import load_structure

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
# per photo: wing window (x range, or y range for the vertical photo), KCU box (x0, x1, y0, y1), span axis
CASES = {1: ((0, 300), (690, 740, 160, 200), "y"), 2: ((990, 1280), (60, 130, 260, 320), "y"),
         3: ((0, 300), (1000, 1070, 290, 340), "y"), 4: ((0, 320), (320, 380, 1060, 1120), "x")}

s = load_structure(REPO / "data" / "GENETRIX-HYDRA-14M" / "structure.yml")
X = np.asarray(s.positions)
W = X[list(s.leading_edge) + list(s.trailing_edge)]
span_m = W[:, 1].max() - W[:, 1].min()
tip_z, top_z = W[np.argmax(W[:, 1]), 2], W[:, 2].max()
arch_m = top_z - tip_z
print(f"model: span {span_m:.2f} m, KCU -> tip line {tip_z:.2f} m ({tip_z / span_m:.2f} span), "
      f"KCU -> top {top_z:.2f} m, arch {arch_m:.2f} m ({arch_m / span_m:.2f} span)")

est = []
for k, (win, box, axis) in CASES.items():
    im = np.asarray(Image.open(HERE / f"hydra{k}.jpg").convert("RGB")).astype(int)
    R, G, B = im[..., 0], im[..., 1], im[..., 2]
    obj = (R > B + 30) | ((R + G + B) < 140)
    wing = np.zeros_like(obj)
    if axis == "y":
        wing[:, win[0]:win[1]] = obj[:, win[0]:win[1]]
    else:
        wing[win[0]:win[1], :] = obj[win[0]:win[1], :]
    ys, xs = np.nonzero(wing)
    ky, kx = np.nonzero(obj[box[2]:box[3], box[0]:box[1]])
    kcu = np.array([kx.mean() + box[0], ky.mean() + box[2]])
    if axis == "y":
        t1, t2 = np.array([xs[ys == ys.min()].mean(), ys.min()]), np.array([xs[ys == ys.max()].mean(), ys.max()])
    else:
        t1, t2 = np.array([xs.min(), ys[xs == xs.min()].mean()]), np.array([xs.max(), ys[xs == xs.max()].mean()])
    span = np.linalg.norm(t2 - t1)
    u, v = (t2 - t1) / span, kcu - t1
    tipline = abs(u[0] * v[1] - u[1] * v[0])
    top = np.hypot(xs - kcu[0], ys - kcu[1]).max()
    arch = top - tipline
    d_tip = tipline / arch * arch_m
    est.append((d_tip, d_tip + arch_m))
    print(f"hydra{k}: KCU -> tip line {tipline / span:.2f} span, arch {arch / span:.2f} span "
          f"-> KCU {d_tip:.1f} m below the tip line, {d_tip + arch_m:.1f} m below the top "
          f"(span scale alone: {tipline / span * span_m:.1f} / {top / span * span_m:.1f} m)")
e = np.array(est)
print(f"median: KCU {np.median(e[:, 0]):.1f} m below the tip line (model {tip_z:.1f}), "
      f"{np.median(e[:, 1]):.1f} m below the top (model {top_z:.1f})")
