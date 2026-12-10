"""Oriol's suggestion (2026-11-13): lengthen the two outer TE bridle lines (br3, br4) on each side.

    venv/Scripts/python.exe hydraworks/make_br_test.py 0.10          -> data/GENETRIX-HYDRA-14M-BR34P10/
    venv/Scripts/python.exe hydraworks/make_br_test.py -0.05         -> data/GENETRIX-HYDRA-14M-BR34M05/
    venv/Scripts/python.exe hydraworks/make_br_test.py 0.20 br4      -> data/GENETRIX-HYDRA-14M-BR4P20/

Copies data/GENETRIX-HYDRA-14M (git-excluded test folder) with the named lines' rest lengths + dL [m]
on both sides (default br3 and br4). Prints the folder name.
"""
import shutil
import sys
from pathlib import Path

from awetrim.aerostructural.coupled.awesio_structure import load_structure

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
dl = float(sys.argv[1])
lines = tuple(sys.argv[2:]) or ("br3", "br4")
src = REPO / "data" / "GENETRIX-HYDRA-14M"
prefix = "BR" + "".join(l[2:] for l in lines)          # br3 br4 -> BR34, br4 -> BR4
dst = REPO / "data" / f"GENETRIX-HYDRA-14M-{prefix}{'P' if dl >= 0 else 'M'}{round(abs(dl) * 100):02d}"
dst.mkdir(exist_ok=True)
for f in ("aero_geometry.yaml", "as_config.yaml", "system.yaml"):
    shutil.copy(src / f, dst / f)
if not (dst / "2D_polars_masure").exists():
    shutil.copytree(src / "2D_polars_masure", dst / "2D_polars_masure")
s = load_structure(src / "structure.yml")
seg = s.document["segments"]
H = seg["headers"]
new = {r[0]: r[H.index("rest_length")] + dl for r in seg["data"] if r[H.index("line")] in lines}
assert len(new) == 2 * len(lines), f"expected 2 segments per line, got {sorted(new)}"
s.with_rest_lengths(new).write(dst / "structure.yml")
print(dst.name, {k: round(v, 4) for k, v in new.items()})
