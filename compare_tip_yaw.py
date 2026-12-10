"""Tip yaw: built vs deformed, for Billow results of different KCU sides.

Per run: the y component of the chord direction (TE - LE)/|TE - LE| of the +y outer sections
(aero_geometry.yaml of the result vs the kite's built one; y is the span, the frames differ only
by a shift along x/z), and the spanwise (y) displacement of the rear bridle knots and the tip TE
(structure.yml snapshot vs the built structure, same node names).

    venv/Scripts/python.exe hydraworks/compare_tip_yaw.py LABEL=RESULT_DIR:KITE ...
"""
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
SECTIONS = range(5)            # +y tip inwards: 0 = tip
NODES = ["1", "2", "78", "82", "84"]  # tip LE, tip TE, rear knots (NOTES "Tip yaw: root cause")


def load_yaml(path):
    raw = Path(path).read_bytes()
    try:
        return yaml.safe_load(raw.decode("utf-8"))
    except UnicodeDecodeError:
        return yaml.safe_load(raw.decode("cp1252"))


def chord_y(geo_path):
    d = np.array(load_yaml(geo_path)["wing_sections"]["data"], float)
    if d[0, 2] < 0:                       # +y tip first
        d = d[::-1]
    c = d[:, 4:7] - d[:, 1:4]
    return c[:, 1] / np.linalg.norm(c, axis=1)


def node_y(struct_path):
    doc = load_yaml(struct_path)
    h = doc["points"]["headers"]
    i, p = h.index("name"), h.index("pos_ENU")
    return {r[i]: float(r[p][1]) for r in doc["points"]["data"]}


rows = []
for arg in sys.argv[1:]:
    label, rest = arg.split("=", 1)
    res, kite = rest.rsplit(":", 1)
    res, data = Path(res), REPO / "data" / kite
    cy_b, cy_d = chord_y(data / "aero_geometry.yaml"), chord_y(res / "aero_geometry.yaml")
    ny_b, ny_d = node_y(data / "structure.yml"), node_y(res / "structure.yml")
    rows.append((label, cy_b, cy_d, ny_b, ny_d))

print("chord direction, y component (built -> deformed), +y sections from the tip")
print(f"  {'run':22s}" + "".join(f"   sec {k:<13d}" for k in SECTIONS))
for label, cy_b, cy_d, *_ in rows:
    print(f"  {label:22s}" + "".join(f"  {cy_b[k]:+.2f} -> {cy_d[k]:+.2f}  " for k in SECTIONS))
print("spanwise displacement dy [m] (negative = inboard on the +y side)")
print(f"  {'run':22s}" + "".join(f"  node {n:<6s}" for n in NODES))
for label, _, _, ny_b, ny_d in rows:
    sgn = lambda n: np.sign(ny_b[n]) or 1.0
    print(f"  {label:22s}" + "".join(
        f"  {sgn(n) * (ny_d[n] - ny_b[n]):+.3f}     " if n in ny_d and n in ny_b else "  n/a        "
        for n in NODES))
