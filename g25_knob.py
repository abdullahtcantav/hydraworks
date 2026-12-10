"""G25 test (2026-11-18): the 6 m/s plateau state with Billow's wrinkling knobs.

    G25_REG=1e-8 MFIX=0 MFIX_WIND=6.0 MFIX_PATH="1.90:0,1.90:0.025" MFIX_TAG=_g25_reg1e-8 \
        venv/Scripts/python.exe hydraworks/g25_knob.py

G25_REG sets the membrane kernel's `regularization` (not exposed by AWETrim: patched into structural_billow's
build_membrane_elements). The slack ratio is exposed: MFIX_SPEC="structure.billow.canopy_slack_stiffness_ratio=1e-3".
Everything else is moment_fix_trace.py with MFIX=0 (no load-transfer change). src/ untouched.
"""
import functools
import os
import runpy
from pathlib import Path

from awetrim.aerostructural.billow import structural_billow as sb

if os.environ.get("G25_REG"):
    reg = float(os.environ["G25_REG"])
    sb.build_membrane_elements = functools.partial(sb.build_membrane_elements, regularization=reg)
    print(f"[g25] membrane regularization = {reg:g}", flush=True)
runpy.run_path(str(Path(__file__).with_name("moment_fix_trace.py")), run_name="__main__")
