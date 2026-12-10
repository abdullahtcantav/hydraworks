"""Dry run of SurfplanAdapter 0.1.0 on the Hydra 14m SurfPlan export (wing + bridle).

    venv/Scripts/python.exe hydraworks/run_adapter.py

Writes adapter_out/: aero_geometry.yaml (wing only), config_kite.yaml (wing + bridle),
the adapter's struc_geometry yaml (old PSM format) and the fitted profile parameters.
Masses are the adapter's defaults (total_wing_mass 10 kg): placeholders, not the kite's.
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")

from SurfplanAdapter.process_wing import main_process_wing
from SurfplanAdapter.process_bridle_lines import main_process_bridle_lines
from SurfplanAdapter.generate_yaml import main_generate_yaml

HERE = Path(__file__).resolve().parent
TXT = HERE / "Genetrix Hydra 14m V1.5.2 (Bridle tekenen)_3d.txt"  # the flown 14 m Hydra (report Tab. 1)
OUT = HERE / "adapter_out"

ribs = main_process_wing.main(TXT, profile_load_dir=HERE, profile_save_dir=OUT / "profiles",
                              is_make_plots=False)
bridle = main_process_bridle_lines.main(TXT)
print(f"{len(ribs)} ribs, {len(bridle)} bridle lines")
main_generate_yaml.main(ribs, bridle, yaml_file_path=OUT / "config_kite.yaml",
                        airfoil_type="masure_regression")
