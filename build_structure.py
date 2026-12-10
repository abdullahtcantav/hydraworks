"""Hydra 14m structure in the retired FEM-full format, for the v1.0.0 converter.

    venv/Scripts/python.exe hydraworks/build_structure.py

Writes hydraworks/hydra_struc_geometry_FEM_full.yaml. Convert it to
awesIO with the v1.0.0 converter (a detached worktree at ../AWETrim-v100):

    PYTHONPATH=../AWETrim-v100/src venv/Scripts/python.exe -m \
        awetrim.aerostructural.coupled.awesio_structure \
        hydraworks/hydra_struc_geometry_FEM_full.yaml \
        data/GENETRIX-HYDRA-14M/structure.yml --name GENETRIX-HYDRA-14M

Built from the SurfPlan .txt (V1.5.2, the flown kite), NOT from SurfplanAdapter's
structural files: those put the struts one rib inboard (the adapter drops the folded
tip rib before indexing them) and give the struts a zero LE diameter.

Wing and bridle down to the pigtails: SurfPlan. Frame: SurfplanAdapter's VSM
transform and mid-span chord rotation (as aero_geometry.yaml), shifted so the KCU
is the origin (AWETrim's KA frame: x LE -> TE, y span, z up).

KCU side (ASSUMPTION, see NOTES.md). The kite is designed down to the four pigtails; the
KCU bridle is rigged without CAD, so it is the V3's, placed RELATIVE TO THE CENTRE CHORD
(supervisor's advice, 2026-11-12). The centre-chord frame: x along the centre chord
(LE -> TE), z normal to it towards the wing, y span; the bridle point and the KCU are one
node, as in AWETrim's V3.
- Chordwise: the V3's KCU station x/c on its centre chord, read from
  data/LEI-V3-KITE/structure.yml (0.514).
- Depth: 9.50 m below the centre chord (report Table 1, bridle height from the wing top to
  the bridle point; the centre chord is the wing top in this frame). Not scaled with chord:
  the 2012-15 V3 flew 9.3-9.6 m with a 30 % longer chord.
- The V3's KCU side: front pigtails -> power line -> KCU; depower tape (1.9 m) and
  steering tapes (1.6 m) from the KCU, their ends at the V3's offsets from the KCU taken
  in the V3's centre-chord frame (its chord is tilted 0.99 deg in its file); per side a
  pulley rope M from the depower tape end over a pulley at the rear pigtail to the
  steering tape end. Power line and M rest lengths: straight distances of this built shape.
"""
import os
import sys
from pathlib import Path

import numpy as np
import yaml
from SurfplanAdapter.utils import (
    compute_midspan_chord_alignment_rotation_about_y,
    rotate_coordinate_around_y_vsm,
    transform_coordinate_system_surfplan_to_VSM,
)

HERE = Path(__file__).resolve().parent
TXT = HERE / "Genetrix Hydra 14m V1.5.2 (Bridle tekenen)_3d.txt"
OUT = Path(os.environ.get("HYDRA_STRUCT_OUT", HERE / "hydra_struc_geometry_FEM_full.yaml"))

BRIDLE_HEIGHT = float(os.environ.get("HYDRA_BRIDLE_HEIGHT", 9.50))  # m, report Table 1 (wing top to
                              # bridle point), normal to the centre chord; photo test: photo_estimate.py
WING_AND_BRIDLE_MASS = 6.6    # kg, report Table 1 (as flown)
LINE_DIAMETER = 0.0025        # m, report ("typical bridle lines have 2.5 mm"); SurfPlan's
                              # Weights table "Bridle diameter 2,5mm"
CANOPY_DENSITY = 49           # g/m2, SurfPlan's Weights table: sail panels 14.231 m2 x 44 gsm + TE tape
                              # 7.748 m x 4 g/m over the 13.361 m2 upper sail. Gives the wing CoG at
                              # 37.0 % chord (SurfPlan "CoG Chord (rough)": 37.1 %). The rest of the
                              # 6.6 kg (tubes, bladders, fittings, the carbon strut rods) goes on the
                              # tubes by length.
# Not validated for the Hydra (NOTES.md):
PRESSURE_BAR = 8 * 0.0689476  # SurfPlan's inflated-weight pressure, 8 psi
# The V3's KCU side, read from its structure file (KA frame, KCU at the origin)
V3_STRUCTURE = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir()) / "data" / "LEI-V3-KITE" / "structure.yml"
V3_TAPES = {"depower_tape": 1.9, "steering_tape": 1.6}
V3_TAPE_DIAMETER, V3_TAPE_WIDTH = 0.004787307, 0.012
V3_POWER_LINE_D, V3_M_D = 0.004, 0.005
V3_PULLEY_MASS = 0.033
DYNEEMA = {"density": 1499, "youngs_modulus": 109.0e9, "damping_per_stiffness": 0.0}


def centre_chord_frame(le_pts, te_pts):
    """LE point, chord c and the centre-chord basis (e_x, e_y, e_z) of a wing whose
    LE/TE nodes are given; the centre chord is the mean of the two ribs either side of
    y = 0 (both wings have a centre panel, no rib on the plane)."""
    k = np.argsort(np.abs(le_pts[:, 1]))[:2]
    j = np.argsort(np.abs(te_pts[:, 1]))[:2]
    le_c, te_c = le_pts[k].mean(axis=0), te_pts[j].mean(axis=0)
    c = float(np.linalg.norm(te_c - le_c))
    ex = (te_c - le_c) / c
    ey = np.array([0.0, 1.0, 0.0])
    ez = np.cross(ex, ey)
    ez /= np.linalg.norm(ez)
    ey = np.cross(ez, ex)
    return le_c, c, np.vstack([ex, ey, ez])           # rows: the basis


def v3_kcu_side():
    """The V3's KCU station x/c and its tape-end offsets from the KCU, in its
    centre-chord frame."""
    from awetrim.aerostructural.coupled.awesio_structure import load_structure
    s = load_structure(V3_STRUCTURE)
    P = np.asarray(s.positions)
    le_c, c, B = centre_chord_frame(P[np.asarray(s.leading_edge)], P[np.asarray(s.trailing_edge)])
    kcu = P[s.kcu]
    ends = {}
    seg = s.document["segments"]
    for row in (dict(zip(seg["headers"], r)) for r in seg["data"]):
        if row["line"] in V3_TAPES:
            end = next(p for p in row["points"] if p != s.names[s.kcu])
            ends.setdefault(row["line"], []).append(B @ (P[s.index[end]] - kcu))
    x_over_c = float(B[0] @ (kcu - le_c) / c)
    depower = ends["depower_tape"][0]
    steering = max(ends["steering_tape"], key=lambda v: v[1])     # the +y one
    return x_over_c, depower, steering, float(np.degrees(np.arctan2(-B[0][2], B[0][0])))


def read_txt(path):
    lines = open(path, encoding="latin-1").read().splitlines()
    num = lambda s: [float(v.replace(",", ".")) for v in s.split(";")]

    def block(name):
        i = next(k for k, l in enumerate(lines) if l.startswith(name))
        n = int(lines[i + 2])
        return np.array([num(lines[i + 3 + j]) for j in range(n)])

    ribs = block("3d rib positions")
    le_tube = block("LE tube")
    struts = {}
    for k, l in enumerate(lines):
        if l.startswith("Strut "):
            n = int(lines[k + 2])
            struts[int(l.split()[1])] = np.array([num(lines[k + 3 + j]) for j in range(n)])
    i = next(k for k, l in enumerate(lines) if l.startswith("3d Bridle"))
    bridle = []
    for l in lines[i + 2:]:
        p = l.split(";")
        if len(p) < 8:
            break
        bridle.append((np.array(num(";".join(p[:6]))), p[6].strip(), float(p[7].replace(",", "."))))
    return ribs, le_tube, struts, bridle


ribs_sp, le_tube_sp, struts_sp, bridle_sp = read_txt(TXT)
n_ribs = len(ribs_sp)

# --- frame: SurfPlan -> VSM, rotated as the adapter does, KCU at the origin ---
to_vsm = lambda p: np.asarray(transform_coordinate_system_surfplan_to_VSM(p), dtype=float)
ribs_data = [{"LE": to_vsm(r[0:3]), "TE": to_vsm(r[3:6])} for r in ribs_sp]
theta = compute_midspan_chord_alignment_rotation_about_y(ribs_data)
rot = lambda p: rotate_coordinate_around_y_vsm(p, theta)

amain = next(b for b in bridle_sp if b[1] == "amain")
V3_X_OVER_C, V3_DEPOWER_C, V3_STEERING_C, V3_CHORD_TILT = v3_kcu_side()
le_rot = np.array([rot(to_vsm(r[0:3])) for r in ribs_sp])
te_rot = np.array([rot(to_vsm(r[3:6])) for r in ribs_sp])
LE_C, CHORD, BASIS = centre_chord_frame(le_rot, te_rot)
kcu = LE_C + V3_X_OVER_C * CHORD * BASIS[0] - BRIDLE_HEIGHT * BASIS[2]
# TEST (2026-11-13, tip-yaw cause): HYDRA_KCU_AT=design_tow puts the KCU where SurfPlan's rear
# lines (BRI) meet the symmetry plane, the tow point the bridle was designed for; the rear
# pigtails are then in line with the KCU. Default "v3" = the assumption above.
KCU_AT = os.environ.get("HYDRA_KCU_AT", "v3")
if KCU_AT == "design_tow":
    _b = next(b for b in bridle_sp if b[1] == "BRI")
    _top, _bot = rot(to_vsm(_b[0][0:3])), rot(to_vsm(_b[0][3:6]))
    kcu = _top + (-_top[1] / (_bot[1] - _top[1])) * (_bot - _top)
elif KCU_AT != "v3":
    raise ValueError(f"HYDRA_KCU_AT={KCU_AT!r}")
ka = lambda p_sp: rot(to_vsm(p_sp)) - kcu
# Tape ends: the V3's topology and tape lengths, placed by kcu_side.equilibrium_kcu_side
# (2026-11-12): the steering end on the line KCU -> rear pigtail, the depower end towards the
# rear pigtails in the symmetry plane, each at its tape length, every line taut. Before:
# the V3's own offsets. Copied with slack (the V3 file: 1.375 m ends on 1.6 m tapes) they
# flew the wing 13.9 deg nose-down in Billow; taut, the pulley at the rear pigtail was still
# 27.6 deg out of equilibrium (the M arms' bisector against the rear line). Equilibrium
# placement removes that; the front pigtails' kink (the SurfPlan bridle aims at a tow point
# ~37 m down, the KCU is at 9.5 m) is a property of the assumed KCU and stays.
sys.path.insert(0, str(HERE))
from kcu_side import equilibrium_kcu_side  # noqa: E402

_bri = next(b for b in bridle_sp if b[1] == "BRI")
_rear_plus_y = max((ka(_bri[0][3:6] * np.array([s, 1.0, 1.0])) for s in (1.0, -1.0)),
                   key=lambda p: p[1])
V3_DEPOWER_END, V3_STEERING_END = equilibrium_kcu_side(
    np.zeros(3), _rear_plus_y, V3_TAPES["depower_tape"], V3_TAPES["steering_tape"])

# --- wing particles: ribs from +y to -y, LE odd ids, TE even ids ---
le = np.array([ka(r[0:3]) for r in ribs_sp])
te = np.array([ka(r[3:6]) for r in ribs_sp])
# .txt order (along the LE), +y first as the V3 file. Not sorted by y: the tip folds
# back (the tip rib lies 2.6 cm inboard of the next), so a sort would misplace it.
order = np.arange(n_ribs) if le[0, 1] > 0 else np.arange(n_ribs)[::-1]
wing_particles, rib_le_id, rib_te_id = [], {}, {}
for k, r in enumerate(order):
    rib_le_id[r], rib_te_id[r] = 2 * k + 1, 2 * k + 2
    wing_particles.append([2 * k + 1, *map(float, le[r])])
    wing_particles.append([2 * k + 2, *map(float, te[r])])
next_id = 2 * n_ribs + 1

# LE tube diameter at each rib: the nearest SurfPlan LE-tube sample
le_tube_pts = np.array([ka(s[0:3]) for s in le_tube_sp])
le_diam = {r: float(le_tube_sp[np.argmin(np.linalg.norm(le_tube_pts - le[r], axis=1)), 3])
           for r in range(n_ribs)}

# --- bridle particles (both sides) ---
bridle_particles, point_id = [], {}


def pid(p):
    """Particle id of a KA point, creating it on first use."""
    global next_id
    key = tuple(np.round(p, 6))
    if key not in point_id:
        point_id[key] = next_id
        bridle_particles.append([next_id, *map(float, p)])
        next_id += 1
    return point_id[key]


connections, line_rows, half_tops = [], {}, []
for coords, name, length in bridle_sp:
    for side in (1.0, -1.0):
        mirror = np.array([side, 1.0, 1.0])               # SurfPlan x is the span
        top, bottom = ka(coords[0:3] * mirror), ka(coords[3:6] * mirror)
        connections.append([name, pid(top), pid(bottom)])
    line_rows[name] = [name, length, LINE_DIAMETER, "dyneema", "noncompressive"]
tops = {b[1] for b in bridle_sp}
bottoms_used_as_top = {tuple(np.round(b[0][3:6], 6)) for b in bridle_sp}
attachments = [(b[1], b[0][0:3]) for b in bridle_sp
               if tuple(np.round(b[0][0:3], 6)) not in bottoms_used_as_top]

# --- struts: the two tip ribs (wingtip tube) and the six SurfPlan struts ---
tip_ribs = [order[0], order[-1]]
strut_ribs = {}                                         # rib index -> SurfPlan strut samples
for strut_no, samples in struts_sp.items():
    strut_ribs[strut_no - 1] = samples                 # "Strut N" sits on rib N (1-based)


def segment_distance(p, a, b):
    s = np.clip(np.dot(p - a, b - a) / np.dot(b - a, b - a), 0.0, 1.0)
    return np.linalg.norm(p - (a + s * (b - a)))


def rib_of_tab(p):
    """The strut or tip rib whose LE-TE line passes closest to tab p (struts slant
    spanwise towards the TE, so the nearest rib by y is wrong for the rear tabs)."""
    candidates = list(tip_ribs) + list(strut_ribs)
    return min(candidates, key=lambda r: segment_distance(p, le[r], te[r]))


def chain(r):
    """LE node, the bridle tabs on rib r (by chordwise projection), TE node."""
    a, b = le[r], te[r]
    tabs = []
    for name, top_sp in attachments:
        for side in (1.0, -1.0):
            p = ka(top_sp * np.array([side, 1.0, 1.0]))
            if rib_of_tab(p) == r:
                s = np.dot(p - a, b - a) / np.dot(b - a, b - a)
                tabs.append((s, point_id[tuple(np.round(p, 6))], name))
    tabs.sort()
    return [rib_le_id[r], *[t[1] for t in tabs], rib_te_id[r]], [t[2] for t in tabs]


strut_tubes, tab_report = [], []
for k, r in enumerate(sorted(set(tip_ribs) | set(strut_ribs), key=lambda r: rib_le_id[r])):
    nodes, names = chain(r)
    if r in tip_ribs:
        d = le_diam[r]
        row = [f"le_tip_{k}", rib_le_id[r], rib_te_id[r], d, d, d, nodes]
    else:
        samples = strut_ribs[r]
        nonzero = samples[samples[:, 3] > 0, 3]
        row = [f"strut_{k}", rib_le_id[r], rib_te_id[r], float(nonzero[0]), float(nonzero[-1]),
               le_diam[r], nodes]
    strut_tubes.append(row)
    tab_report.append((row[0], round(float(le[r][1]), 3), names))

on_wing = {i for row in strut_tubes for i in row[6][1:-1]}
tab_ids = {point_id[tuple(np.round(ka(t * np.array([s, 1.0, 1.0])), 6))]
           for _, t in attachments for s in (1.0, -1.0)}
assert tab_ids == on_wing, f"bridle tabs off every strut chain: {sorted(tab_ids - on_wing)}"

leading_edge_tubes = []
ids = [rib_le_id[r] for r in order]
for k in range(n_ribs - 1):
    r0, r1 = order[k], order[k + 1]
    leading_edge_tubes.append([f"le_run_{k + 1}", ids[k], ids[k + 1], 0.5 * (le_diam[r0] + le_diam[r1])])

# --- KCU side (the V3's, see the docstring) ---
depower_end = pid(V3_DEPOWER_END)
for side in (1.0, -1.0):
    front = ka(amain[0][3:6] * np.array([side, 1.0, 1.0]))
    bri = next(b for b in bridle_sp if b[1] == "BRI")
    rear = ka(bri[0][3:6] * np.array([side, 1.0, 1.0]))
    # the steering end on the SAME side (y sign) as this rear pigtail (SurfPlan's x mirror
    # and the KA y need not share a sign)
    steer_end = pid(V3_STEERING_END * np.array([1.0, np.sign(rear[1]), 1.0]))
    connections.append(["power_line", pid(front), 0])
    connections.append(["M", depower_end, pid(rear), steer_end])     # pulley at the rear pigtail
    connections.append(["steering_tape", steer_end, 0])
    power_l0 = float(np.linalg.norm(front))
    m_l0 = float(np.linalg.norm(rear - V3_DEPOWER_END)
                 + np.linalg.norm(rear - V3_STEERING_END * np.array([1.0, np.sign(rear[1]), 1.0])))
connections.append(["depower_tape", depower_end, 0])
line_rows["power_line"] = ["power_line", power_l0, V3_POWER_LINE_D, "dyneema", "noncompressive"]
line_rows["M"] = ["M", m_l0, V3_M_D, "dyneema", "pulley"]
for tape, l0 in V3_TAPES.items():
    line_rows[tape] = [tape, l0, V3_TAPE_DIAMETER, "dyneema", "noncompressive", V3_TAPE_WIDTH]

# --- mass: the report's wing + bridle, less the SurfPlan bridle lines ---
area = np.pi * (LINE_DIAMETER / 2) ** 2
surfplan_line_mass = 2 * sum(l for _, _, l in bridle_sp) * area * DYNEEMA["density"]

doc = {
    "bridle_point_node": [0, 0, 0],
    "pulley_mass": V3_PULLEY_MASS,
    "pressure": float(PRESSURE_BAR),
    "canopy_density": CANOPY_DENSITY,
    "mass_without_bridles": float(WING_AND_BRIDLE_MASS - surfplan_line_mass),
    "dyneema": DYNEEMA,
    "fixed_point_indices": [0],
    "wing_particles": {"headers": ["id", "x", "y", "z"], "data": wing_particles},
    "strut_tubes": {"headers": ["name", "ci", "cj", "strut_diam_le", "strut_diam_te",
                                "le_diameter", "node_indices"], "data": strut_tubes},
    "leading_edge_tubes": {"headers": ["name", "ci", "cj", "diameter"], "data": leading_edge_tubes},
    "bridle_particles": {"headers": ["id", "x", "y", "z"], "data": bridle_particles},
    "bridle_connections": {"headers": ["name", "ci", "cj"], "data": connections},
    "bridle_lines": {"headers": ["name", "l0", "d", "material", "linktype", "w"],
                     "data": list(line_rows.values())},
}
with open(OUT, "w", encoding="utf-8") as handle:
    yaml.safe_dump(doc, handle, sort_keys=False, default_flow_style=None)

top = max(p[3] for p in wing_particles)
print(f"chord rotation {np.degrees(theta):.2f} deg; wing top {top:.3f} m above the KCU")
print(f"V3: KCU at x/c {V3_X_OVER_C:.4f} (its chord tilted {V3_CHORD_TILT:.2f} deg); "
      f"tape ends in chord frame: depower {np.round(V3_DEPOWER_C, 4)}, steering {np.round(V3_STEERING_C, 4)}")
_k = kcu - LE_C
print(f"Hydra: centre chord {CHORD:.4f} m; KCU ({KCU_AT}) at x/c {BASIS[0] @ _k / CHORD:.4f}, "
      f"{-(BASIS[2] @ _k):.2f} m below the chord")
print(f"{len(wing_particles)} wing + {len(bridle_particles)} bridle particles, "
      f"{len(connections)} connections, {len(line_rows)} line types")
print(f"power line {power_l0:.3f} m, M rope {m_l0:.3f} m; "
      f"SurfPlan lines {surfplan_line_mass:.3f} kg -> wing {doc['mass_without_bridles']:.3f} kg")
for name, y, names in tab_report:
    print(f"  {name:10s} y {y:7.3f}  tabs {names}")
print(f"wrote {OUT}")
