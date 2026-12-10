"""Step-1 single state (examples/1_aerodynamics/solve_single_state.py) on a kite folder, own output folder.

    venv/Scripts/python.exe hydraworks/step2_kcu12/run_step1.py KITE OUT_NAME
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

ROOT = next(p for p in Path(__file__).resolve().parents if (p / "src" / "awetrim").is_dir())
sys.path.insert(0, str(ROOT / "examples" / "1_aerodynamics"))
import solve_single_state as s  # noqa: E402

s.KITE = sys.argv[1]
s.OUTPUT_DIR = str(Path(__file__).resolve().parent / "step1" / sys.argv[2])
s.SHOW = False
s.main()
