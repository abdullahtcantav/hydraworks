"""Variant kite folders of the working Hydra model (KCU 12.2 m) for the Step-2 re-runs (sweep.py).

    venv/Scripts/python.exe hydraworks/step2_kcu12/make_variants.py

Writes data/GENETRIX-HYDRA-14M-KCU12-<tag>/ (git-excluded):
  P<p>BAR    every tube at p bar                        (as ../make_pressure_test.py)
  BR34P/Mxx  br3 and br4 rest length + dl on both sides (as ../make_br_test.py)
  BR4P20, BR3P20  one line only, +0.20 m
  FLATPLATE  Masure polars with a 2-D flat-plate post-stall above 20-30 deg (as ../make_flatplate_test.py)
"""
import shutil
from pathlib import Path

import numpy as np

from awetrim.aerostructural.coupled.awesio_structure import Structure, load_structure

REPO = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
SRC = REPO / "data" / "GENETRIX-HYDRA-14M-KCU12"
POLARS = "2D_polars_masure"


def tag(x):
    return f"{x:g}".replace(".", "p").replace("-", "m")


def copy_base(dst, files=("aero_geometry.yaml", "as_config.yaml", "system.yaml", "rom_config_aerostructural.yaml"), polars=True):
    dst.mkdir(exist_ok=True)
    for f in files:
        shutil.copy(SRC / f, dst / f)
    if polars and not (dst / POLARS).exists():
        shutil.copytree(SRC / POLARS, dst / POLARS)


def pressure(p_bar):
    dst = REPO / "data" / f"{SRC.name}-P{tag(p_bar)}BAR"
    copy_base(dst)
    doc = load_structure(SRC / "structure.yml").document
    col = doc["tubes"]["headers"].index("pressure")
    for row in doc["tubes"]["data"]:
        row[col] = p_bar * 1e5
    Structure(doc).write(dst / "structure.yml")
    print(dst.name, f"{load_structure(dst / 'structure.yml').pressure_bar:.3f} bar")


def lines(dl, names=("br3", "br4")):
    prefix = "BR" + "".join(n[2:] for n in names)
    dst = REPO / "data" / f"{SRC.name}-{prefix}{'P' if dl >= 0 else 'M'}{round(abs(dl) * 100):02d}"
    copy_base(dst)
    s = load_structure(SRC / "structure.yml")
    seg = s.document["segments"]
    h = seg["headers"]
    new = {r[0]: r[h.index("rest_length")] + dl for r in seg["data"] if r[h.index("line")] in names}
    assert len(new) == 2 * len(names), sorted(new)
    s.with_rest_lengths(new).write(dst / "structure.yml")
    print(dst.name, {k: round(x, 4) for k, x in new.items()})


def flatplate(a0=20.0, a1=30.0, amax=90.0):
    dst = REPO / "data" / f"{SRC.name}-FLATPLATE"
    copy_base(dst, files=("as_config.yaml", "system.yaml", "structure.yml", "rom_config_aerostructural.yaml"), polars=False)
    (dst / POLARS).mkdir(exist_ok=True)
    for f in sorted((SRC / POLARS).glob("*.csv")):
        a, cl, cd, cm = np.loadtxt(f, delimiter=",", skiprows=1).T
        alpha = np.arange(a[0], amax + 0.25, 0.5)
        r = np.radians(alpha)
        t = np.clip((alpha - a0) / (a1 - a0), 0, 1)
        w = t * t * (3 - 2 * t)
        out = np.c_[alpha,
                    (1 - w) * np.interp(alpha, a, cl) + w * np.sin(2 * r),
                    (1 - w) * np.interp(alpha, a, cd) + w * 2 * np.sin(r) ** 2,
                    np.interp(np.minimum(alpha, a0), a, cm)]
        np.savetxt(dst / POLARS / f.name, out, delimiter=",", header="alpha,Cl,Cd,Cm", comments="", fmt="%.6f")
    text = (SRC / "aero_geometry.yaml").read_bytes().decode("utf-8")
    old = "alpha_range: [-10, 31, 0.5]"
    assert old in text, "alpha_range line not found"
    (dst / "aero_geometry.yaml").write_text("# TEST copy: flat-plate post-stall above 20-30 deg\n"
                                            + text.replace(old, f"alpha_range: [-10, {amax:g}, 0.5]"),
                                            encoding="utf-8")
    print(dst.name)


if __name__ == "__main__":
    for p in (0.2, 0.3, 0.4, 0.7):
        pressure(p)
    for d in (-0.10, -0.05, 0.05, 0.10, 0.15, 0.20):
        lines(d)
    lines(0.20, ("br4",))
    lines(0.20, ("br3",))
    flatplate()
