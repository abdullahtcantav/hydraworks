"""A KCU side that is in equilibrium in the kite's design shape (kite-independent).

A CAD/SurfPlan kite is designed down to its pigtails; the KCU side (power lines, tapes,
the pulley rope M) is rigged without CAD. When it is added by hand -- e.g. copied from the
LEI-V3 -- nothing makes the design shape an equilibrium of the flexible bridle, and a
coupled (Billow) run rotates the wing until it is one (the Hydra: -12 deg of pitch, the
design alpha 4.6 deg flown at 0.4 deg). This module places the KCU side so that it IS one.

Reasoning (rigid design shape, symmetric flight, the KCU = the bridle point, as in
AWETrim's structures):

- the trim balances the moments about the KCU: the resultant of the loads above the
  pigtails passes through it;
- the power lines run from the front pigtails straight to the KCU, so their forces have no
  moment about it; the rear pigtails' forces must then have no PITCH moment about it either:
  each pulls along (KCU - pigtail), plus any lateral (y) component;
- a node held by two lines only is in equilibrium only when they are collinear: the
  steering-tape end (tape + one M arm) lies ON the line KCU -> rear pigtail, at the tape
  length from the KCU;
- the depower-tape end (tape + both M arms) is in equilibrium when the tape points along the
  M arms' resultant: on the ray from the KCU towards the rear pigtails' projection on the
  symmetry plane, at its tape length;
- the pulley at the rear pigtail then sees two arms whose bisector lies in the plane of the
  radial direction and y, so the rear lines' pull is radial plus lateral, as required.

The M rope is taut: its rest length is the built distance of its two arms. No load
magnitude enters, only the KCU, the pigtails and the tape lengths.

``check_bridle(structure)`` is the matching pre-flight check for ANY structure.yml: slack
lines, pulley misalignment and non-collinear two-line nodes in the built shape.
"""
from __future__ import annotations

import numpy as np


def equilibrium_kcu_side(kcu, rear_pigtail, depower_tape: float, steering_tape: float,
                         y_axis=(0.0, 1.0, 0.0)):
    """Tape-end positions for a V3-type KCU side, in equilibrium in the design shape.

    ``kcu``: KCU (bridle point) position; ``rear_pigtail``: the +y rear pigtail (the M
    pulley's node); the -y side is its mirror. Returns ``(depower_end, steering_end_plus_y)``.
    """
    kcu, pig = np.asarray(kcu, float), np.asarray(rear_pigtail, float)
    y = np.asarray(y_axis, float) / np.linalg.norm(y_axis)
    radial = pig - kcu
    steering_end = kcu + steering_tape * radial / np.linalg.norm(radial)
    in_plane = radial - np.dot(radial, y) * y          # the pigtails' projection on y = 0
    depower_end = kcu + depower_tape * in_plane / np.linalg.norm(in_plane)
    return depower_end, steering_end


def _unit(v):
    return v / np.linalg.norm(v)


def check_bridle(structure, slack_tol: float = 1e-3):
    """Geometry-only pre-flight check of a structure's bridle in its built shape.

    Returns a dict:
      ``slack``: lines whose rest length exceeds the built distance by more than
        ``slack_tol`` [m] (name, slack);
      ``pulleys``: per pulley, the angle [deg] between the arms' bisector and the
        opposite of the resultant of the node's other lines (equal tensions assumed; 0 = in
        equilibrium);
      ``two_line_nodes``: free nodes with exactly two lines, and the angle [deg] by which
        they miss being collinear (0 = in equilibrium).
    """
    P = np.asarray(structure.positions, float)
    seg = structure.document["segments"]
    rows = [dict(zip(seg["headers"], r)) for r in seg["data"]]
    by_name = {r["name"]: r for r in rows}
    pos = lambda n: P[structure.index[n]]
    out = {"slack": [], "pulleys": [], "two_line_nodes": []}

    pulleys = (structure.document.get("pulleys") or {}).get("data", [])
    arm_names = {a for _, arms in pulleys for a in arms}
    for name, (a, b) in pulleys:
        ra, rb = by_name[a], by_name[b]
        geom = sum(np.linalg.norm(pos(ra["points"][0]) - pos(ra["points"][1])) for ra in (ra, rb))
        rest = float(ra["rest_length"]) + float(rb["rest_length"])
        if rest - geom > slack_tol:
            out["slack"].append((name, round(rest - geom, 4)))
        mid = (set(ra["points"]) & set(rb["points"])).pop()
        arms = sum(_unit(pos(n) - pos(mid)) for r in (ra, rb) for n in r["points"] if n != mid)
        others = [r for r in rows if mid in r["points"] and r["name"] not in (a, b)]
        if others:
            pull = sum(_unit(pos(next(n for n in r["points"] if n != mid)) - pos(mid)) for r in others)
            angle = np.degrees(np.arccos(np.clip(np.dot(_unit(-arms), _unit(pull)), -1, 1)))
            out["pulleys"].append((name, mid, [r["name"] for r in others], round(float(angle), 2)))

    fixed = {structure.names[i] for i in np.flatnonzero(np.asarray(structure.fixed))} \
        if getattr(structure, "fixed", None) is not None else {structure.names[structure.kcu]}
    wing = {structure.names[i] for i in list(structure.leading_edge) + list(structure.trailing_edge)}
    for r in rows:
        if r["name"] in arm_names or r.get("linktype") == "inflatable_tube":
            continue
        a, b = r["points"]
        geom = np.linalg.norm(pos(a) - pos(b))
        if float(r["rest_length"]) - geom > slack_tol:
            out["slack"].append((r["name"], round(float(r["rest_length"]) - geom, 4)))
    line_rows = [r for r in rows if r.get("linktype") != "inflatable_tube" and r.get("line")]
    degree = {}
    for r in line_rows:
        for n in r["points"]:
            degree.setdefault(n, []).append(r)
    for node, lines in degree.items():
        if len(lines) != 2 or node in fixed or node in wing:
            continue
        if any(r["name"] in arm_names for r in lines) and len({id(r) for r in lines}) == 2:
            # a pulley's middle node is checked above; an arm end with one other line is a
            # plain two-line node
            if all(node in r["points"] and r["name"] in arm_names for r in lines):
                continue
        dirs = [_unit(pos(next(n for n in r["points"] if n != node)) - pos(node)) for r in lines]
        angle = np.degrees(np.arccos(np.clip(-np.dot(dirs[0], dirs[1]), -1, 1)))
        out["two_line_nodes"].append((node, [r["name"] for r in lines], round(float(angle), 2)))
    return out


if __name__ == "__main__":
    import sys

    from awetrim.aerostructural.coupled.awesio_structure import load_structure

    for path in sys.argv[1:]:
        report = check_bridle(load_structure(path))
        print(f"== {path}")
        print("  slack lines [m]:", report["slack"] or "none")
        for name, node, others, angle in report["pulleys"]:
            print(f"  pulley {name} at node {node} (with {others}): misalignment {angle} deg")
        bad = [x for x in report["two_line_nodes"] if x[2] > 0.5]
        print(f"  two-line nodes: {len(report['two_line_nodes'])}, off collinear > 0.5 deg: {bad or 'none'}")
