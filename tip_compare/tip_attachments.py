"""Which bridle lines attach to each wireframe rib (front x/c<0.5 / rear), V3 vs Hydra."""
import sys
import numpy as np
from awetrim.aerostructural.coupled.awesio_structure import load_structure
from awetrim.aerostructural.wireframe.reduce_fem import _ribs, _chord_fraction

for path in sys.argv[1:]:
    s = load_structure(path)
    pos = np.asarray(s.positions, float)
    ribs = _ribs(s, pos)
    wing = set(s.leading_edge) | set(s.trailing_edge)
    rib_of = {}
    for r, rib in enumerate(ribs):
        for n in rib["nodes"]:
            rib_of[n] = (r, _chord_fraction(pos[n], pos[rib["nodes"][0]], pos[rib["nodes"][-1]]), True)
    for n in wing - set(rib_of):
        r = int(np.argmin([abs(pos[n][1] - pos[rb["nodes"][0]][1]) for rb in ribs]))
        ch = ribs[r]["nodes"]
        rib_of[n] = (r, _chord_fraction(pos[n], pos[ch[0]], pos[ch[-1]]), False)
    print(f"== {path}: {len(ribs)} ribs, names {[rb['name'] for rb in ribs[:4]]} ...")
    rows = {}
    for seg in s.segments if hasattr(s, "segments") else []:
        pass
    # bridle segments: any segment with a 'line' touching a wing node
    import yaml
    doc = yaml.safe_load(open(path, encoding="utf-8"))
    names = [p[0] for p in doc["points"]["data"]]
    idx = {n: i for i, n in enumerate(names)}
    h = doc["segments"]["headers"]
    for row in doc["segments"]["data"]:
        seg = dict(zip(h, row))
        for p in seg["points"]:
            i = idx[p]
            if i in rib_of:
                r, f, on = rib_of[i]
                rows.setdefault(r, []).append((seg["line"] or seg["name"], p, round(f, 2), on))
    for r in range(min(3, len(ribs))):
        rib = ribs[r]
        le, te = pos[rib["nodes"][0]], pos[rib["nodes"][-1]]
        print(f" rib {r} {rib['name']:<16} chord {np.linalg.norm(te-le):.3f} m  y_LE {le[1]:+.3f}")
        for line, p, f, on in sorted(rows.get(r, []), key=lambda t: t[2]):
            print(f"    {'front' if f < 0.5 else 'rear ':5}  x/c {f:+.2f}  node {p:>4}  line {line}  {'on rib' if on else 'off-rib LE/TE node'}")
