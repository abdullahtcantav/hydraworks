"""Is the Hydra model mirror-symmetric about y = 0? (Oriol, 2026-11-13: "make sure the mesh is symmetric")

Checks, each against its mirror image (x, -y, z):
  1. structure.yml: points (position, fixed, extra mass), segments (rest length, diameter, line,
     linktype, tape width), pulleys, canopy faces, bodies + tubes (diameter, pressure, extra mass)
  2. aero_geometry.yaml: sections (LE, TE, VUP, airfoil id / polar)
  3. the VSM mesh the step-1 examples build (panel corners, widths, polars), built shape

Run from the repo root: venv/Scripts/python.exe hydraworks/check_symmetry.py [KITE]
"""
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
KITE = sys.argv[1] if len(sys.argv) > 1 else "GENETRIX-HYDRA-14M"
DATA = Path(KITE) if Path(KITE).is_dir() else REPO / "data" / KITE
KITE_FOLDER = DATA.parent == REPO / "data"
TOL = float(sys.argv[2]) if len(sys.argv) > 2 else 1e-6
M = np.array([1.0, -1.0, 1.0])


def report(title, worst, bad):
    flag = "OK " if not bad else "ASYMMETRIC"
    print(f"  [{flag}] {title}: worst {worst:.3g}" + (f", {len(bad)} issues" if bad else ""))
    for b in bad[:8]:
        print("        ", b)


def nearest_mirror(P):
    """index of each point's mirror image and the distance to it"""
    Q = P * M
    d = np.linalg.norm(P[:, None, :] - Q[None, :, :], axis=2)
    j = d.argmin(axis=1)
    return j, d[np.arange(len(P)), j]


# --------------------------------------------------------------------------- 1. structure
print(f"== {KITE}: structure.yml")
doc = yaml.safe_load((DATA / "structure.yml").read_text(encoding="utf-8"))
tab = lambda k: [dict(zip(doc[k]["headers"], r)) for r in (doc.get(k) or {}).get("data", [])]

pts = tab("points")
names = [p["name"] for p in pts]
P = np.array([p["pos_ENU"] for p in pts], float)
j, dist = nearest_mirror(P)
mir = {names[i]: names[j[i]] for i in range(len(names))}
bad = [(names[i], round(float(dist[i]), 5)) for i in np.flatnonzero(dist > TOL)]
report("point positions", dist.max(), bad)
bad = [(p["name"], k, p[k], pts[j[i]][k]) for i, p in enumerate(pts) for k in ("fixed", "extra_mass", "body")
       if k != "body" and p[k] != pts[j[i]][k]]
report("point fixed / extra_mass", 0.0, bad)

segs = tab("segments")
by_ends = {frozenset(s["points"]): s for s in segs}
bad, worst = [], 0.0
for s in segs:
    m = by_ends.get(frozenset(mir[n] for n in s["points"]))
    if m is None:
        bad.append((s["name"], "no mirror segment"))
        continue
    for k in ("rest_length", "diameter", "tape_width"):
        a, b = s.get(k), m.get(k)
        if (a is None) != (b is None) or (a is not None and abs(a - b) > TOL):
            bad.append((s["name"], m["name"], k, a, b))
        elif a is not None:
            worst = max(worst, abs(a - b))
    for k in ("line", "linktype", "material"):
        if s.get(k) != m.get(k):
            bad.append((s["name"], m["name"], k, s.get(k), m.get(k)))
report("segments (rest length, diameter, line, linktype)", worst, bad)

seg_by_name = {s["name"]: s for s in segs}
pul = tab("pulleys")
pul_sets = {frozenset(frozenset(seg_by_name[a]["points"]) for a in p["segments"]): p["name"] for p in pul}
bad = []
for p in pul:
    key = frozenset(frozenset(mir[n] for n in seg_by_name[a]["points"]) for a in p["segments"])
    if key not in pul_sets:
        bad.append((p["name"], "no mirror pulley"))
report("pulleys", 0.0, bad)

faces = tab("canopy_faces")
face_sets = {frozenset(f["points"]) for f in faces}
bad = [f["name"] for f in faces if frozenset(mir[n] for n in f["points"]) not in face_sets]
report("canopy faces", 0.0, bad)

bodies = tab("bodies")
B = np.array([b["pos_ENU"] for b in bodies], float)
jb, db = nearest_mirror(B)
bmir = {bodies[i]["name"]: bodies[jb[i]]["name"] for i in range(len(bodies))}
bad = [(bodies[i]["name"], round(float(db[i]), 5)) for i in np.flatnonzero(db > TOL)]
bad += [(b["name"], "extra_mass", b["extra_mass"], bodies[jb[i]]["extra_mass"])
        for i, b in enumerate(bodies) if abs(b["extra_mass"] - bodies[jb[i]]["extra_mass"]) > TOL]
report("bodies (position, extra mass)", db.max(), bad)

tubes = tab("tubes")
tube_by = {frozenset(t["bodies"]): t for t in tubes}
bad = []
for t in tubes:
    m = tube_by.get(frozenset(bmir[b] for b in t["bodies"]))
    if m is None:
        bad.append((t["name"], "no mirror tube"))
    elif abs(t["diameter"] - m["diameter"]) > TOL or t["pressure"] != m["pressure"]:
        bad.append((t["name"], m["name"], t["diameter"], m["diameter"], t["pressure"], m["pressure"]))
report("tubes (diameter, pressure)", 0.0, bad)

st = tab("spanwise_stations")
bad = []
st_sets = {frozenset(s["points"]): s for s in st}
for s in st:
    m = st_sets.get(frozenset(mir[n] for n in s["points"]))
    if m is None or abs((s["le_diameter"] or 0) - (m["le_diameter"] or 0)) > TOL:
        bad.append((s["name"], None if m is None else m["name"]))
report("spanwise stations", 0.0, bad)

# --------------------------------------------------------------------------- 2. aero geometry
print(f"== {KITE}: aero_geometry.yaml")
raw = (DATA / "aero_geometry.yaml").read_bytes()
try:
    geo = yaml.safe_load(raw.decode("utf-8"))
except UnicodeDecodeError:
    geo = yaml.safe_load(raw.decode("cp1252"))
sec = np.array(geo["wing_sections"]["data"], float)          # id, LE, TE, VUP
ids, LE, TE, VUP = sec[:, 0].astype(int), sec[:, 1:4], sec[:, 4:7], sec[:, 7:10]
n = len(ids)
print(f"  {n} sections, y from {LE[0, 1]:+.3f} to {LE[-1, 1]:+.3f}")
bad, worst = [], 0.0
for i in range(n):
    k = n - 1 - i
    e = max(np.abs(LE[i] - LE[k] * M).max(), np.abs(TE[i] - TE[k] * M).max())
    v = np.abs(VUP[i] / np.linalg.norm(VUP[i]) - VUP[k] / np.linalg.norm(VUP[k]) * M).max()
    worst = max(worst, e)
    if e > TOL or v > 1e-4 or ids[i] != ids[k]:
        bad.append((i, k, int(ids[i]), int(ids[k]), round(e, 6), round(v, 6)))
report("sections LE/TE (and VUP direction, airfoil id)", worst, bad)

# --------------------------------------------------------------------------- 3. VSM mesh
if not KITE_FOLDER:
    sys.exit(0)
print(f"== {KITE}: VSM mesh (step-1 load_kite, built shape)")
sys.path.insert(0, str(REPO / "examples" / "1_aerodynamics"))
import contextlib, io, logging  # noqa: E401,E402
logging.disable(logging.WARNING)
from awetrim.aerostructural.case import Case  # noqa: E402
from common import load_kite  # noqa: E402

case = Case(elevation_deg=0.0, azimuth_deg=0.0, course_deg=90.0, distance_radial=300.0,
            speed_radial=1.5, timeder_speed_tangential=0.0, timeder_speed_radial=0.0,
            wind={"model": "uniform", "speed_wind_ref": 6.0},
            power_tape_extension=0.0, steering_tape_extension=0.0)
with contextlib.redirect_stdout(io.StringIO()):
    kite = load_kite(KITE, case, shape="built")
panels = kite.body.panels
corners = np.array([[p.corner_points[c] for c in range(4)] for p in panels], float)
cp = corners.mean(axis=1)
width = np.array([p.width for p in panels], float)
print(f"  {len(panels)} panels")
jp, dp = nearest_mirror(cp)
bad = [(i, int(jp[i]), round(float(dp[i]), 5)) for i in np.flatnonzero(dp > 1e-5)]
report("panel centres", dp.max(), bad)
dw = np.abs(width - width[jp])
report("panel widths", dw.max(), [(i, int(jp[i]), width[i], width[jp[i]]) for i in np.flatnonzero(dw > 1e-6)])
pol = [np.asarray(p.panel_polar_data) if getattr(p, "panel_polar_data", None) is not None else None
       for p in panels]
if pol[0] is not None:
    dpol = np.array([np.abs(pol[i] - pol[jp[i]]).max() for i in range(len(panels))])
    report("panel polars", dpol.max(), [(i, int(jp[i]), round(float(dpol[i]), 5))
                                        for i in np.flatnonzero(dpol > 1e-6)])
else:
    print("  (panel polars not exposed by this VSM version; skipped)")
