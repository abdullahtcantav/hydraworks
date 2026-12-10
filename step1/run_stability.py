"""examples/1_aerodynamics/compute_stability_derivatives.py on the Hydra (inputs block unchanged except the kite and the output folder).

    venv/Scripts/python.exe hydraworks/step1/run_stability.py
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "1_aerodynamics"))
import compute_stability_derivatives as s  # noqa: E402

s.KITE = os.environ.get("HYDRA_KITE", "GENETRIX-HYDRA-14M-KCU12")  # the working kite (KCU 12.2 m)
s.OUTPUT_DIR = str(Path(__file__).resolve().parent / "stability")
s.SHOW = False
s.main()
