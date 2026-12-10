"""The KCU-distance estimate of photo_estimate.py drawn on the four photos hydra1-4.jpg.

    venv/Scripts/python.exe hydraworks/plot_photo_estimate.py

Per photo: wing tips and the tip line (blue), KCU (orange) and its distance to the tip line, wing
point farthest from the KCU (arch top, green) and the arch depth. Same detection as photo_estimate.py
(its CASES windows); the arch depth of the model (1.98 m) sets the scale.
"""
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from awetrim.aerostructural.coupled.awesio_structure import load_structure

HERE = Path(__file__).resolve().parent
REPO = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(REPO / "hydraworks" / "figures"))
import style  # noqa: E402

CASES = {1: ((0, 300), (690, 740, 160, 200), "y"), 2: ((990, 1280), (60, 130, 260, 320), "y"),
         3: ((0, 300), (1000, 1070, 290, 340), "y"), 4: ((0, 320), (320, 380, 1060, 1120), "x")}

s = load_structure(REPO / "data" / "GENETRIX-HYDRA-14M" / "structure.yml")
X = np.asarray(s.positions)
W = X[list(s.leading_edge) + list(s.trailing_edge)]
ARCH_M = W[:, 2].max() - W[np.argmax(W[:, 1]), 2]


def detect(k):
    win, box, axis = CASES[k]
    img = Image.open(HERE / f"hydra{k}.jpg").convert("RGB")
    im = np.asarray(img).astype(int)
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
        t1 = np.array([xs[ys == ys.min()].mean(), ys.min()])
        t2 = np.array([xs[ys == ys.max()].mean(), ys.max()])
    else:
        t1 = np.array([xs.min(), ys[xs == xs.min()].mean()])
        t2 = np.array([xs.max(), ys[xs == xs.max()].mean()])
    u = (t2 - t1) / np.linalg.norm(t2 - t1)
    foot = t1 + u * np.dot(kcu - t1, u)                      # KCU projected on the tip line
    dist = np.hypot(xs - kcu[0], ys - kcu[1])
    top = np.array([xs[np.argmax(dist)], ys[np.argmax(dist)]])
    tipline = np.linalg.norm(kcu - foot)
    arch = dist.max() - tipline
    d_tip = tipline / arch * ARCH_M
    return img, t1, t2, kcu, foot, top, d_tip, d_tip + ARCH_M


style.apply()
fig, axes = plt.subplots(2, 2, figsize=(11, 9))
results = []
for ax, k in zip(axes.flat, CASES):
    img, t1, t2, kcu, foot, top, d_tip, d_top = detect(k)
    results.append(d_top)
    ax.imshow(img)
    ax.plot(*zip(t1, t2), color=style.BLUE, lw=1.5)
    ax.plot(*zip(t1, t2), "o", color=style.BLUE, ms=6, label="wing tips / tip line")
    ax.plot(*zip(kcu, foot), color=style.ORANGE, lw=1.5, ls="--")
    ax.plot(*kcu, "o", color=style.ORANGE, ms=7, label=f"KCU: {d_tip:.1f} m below tip line")
    ax.plot(*top, "o", color=style.AQUA, ms=7, label=f"arch top (arch = {ARCH_M:.2f} m scale)")
    ax.set_title(f"hydra{k}: KCU {d_top:.1f} m below the wing top")
    ax.legend(fontsize=8, loc="lower right", framealpha=0.9, frameon=True)
    ax.set_xticks([]), ax.set_yticks([])
    ax.grid(False)
fig.suptitle(f"KCU distance from the photos: median {np.median(results):.1f} m below the wing top "
             f"(report Table 1: 9.5 m)", y=1.0)
fig.tight_layout()
for ext in ("png", "pdf"):
    fig.savefig(HERE / "figures" / f"F_hydra_photo_kcu.{ext}", dpi=200, bbox_inches="tight")
print("wrote", HERE / "figures" / "F_hydra_photo_kcu.png", [round(r, 1) for r in results])
