"""Test kite with every tube at another inflation pressure (tube-pressure sweep).

    venv/Scripts/python.exe hydraworks/make_pressure_test.py 0.3   -> data/GENETRIX-HYDRA-14M-P0p3BAR/

Copies data/GENETRIX-HYDRA-14M (git-excluded test folder) with the tubes' pressure column set to p [bar].
The Breukels tube law is fitted for 0.1-1 bar (billow inflatable.py); the Hydra file has 0.5516 bar (8 psi).
"""
import shutil
import sys
from pathlib import Path

from awetrim.aerostructural.coupled.awesio_structure import Structure, load_structure

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
BAR_TO_PA = 1e5
p_bar = float(sys.argv[1])
src = REPO / "data" / "GENETRIX-HYDRA-14M"
dst = REPO / "data" / f"GENETRIX-HYDRA-14M-P{p_bar:g}BAR".replace(".", "p")
dst.mkdir(exist_ok=True)
for f in ("aero_geometry.yaml", "as_config.yaml", "system.yaml"):
    shutil.copy(src / f, dst / f)
if not (dst / "2D_polars_masure").exists():
    shutil.copytree(src / "2D_polars_masure", dst / "2D_polars_masure")
doc = load_structure(src / "structure.yml").document
col = doc["tubes"]["headers"].index("pressure")
for row in doc["tubes"]["data"]:
    row[col] = p_bar * BAR_TO_PA
s = Structure(doc)
s.write(dst / "structure.yml")
print(dst.name, f"{load_structure(dst / 'structure.yml').pressure_bar:.3f} bar")
