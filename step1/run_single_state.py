"""examples/1_aerodynamics/solve_single_state.py on the Hydra (inputs block unchanged
except the kite and the output folder).

    venv/Scripts/python.exe hydraworks/step1/run_single_state.py
"""
import os
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "1_aerodynamics"))
import solve_single_state as s  # noqa: E402

s.KITE = os.environ.get("HYDRA_KITE", "GENETRIX-HYDRA-14M-KCU12")  # the working kite (KCU 12.2 m)
s.OUTPUT_DIR = str(Path(__file__).resolve().parent / "single_state")
s.SHOW = False
s.main()
