"""Run EKF-AWE (pinned 52579b9 copy + pandas-3 save fix) on the Hydra's flight 27, non-interactively.

The copy lives next to this file (EKF-AWE_52579b9/, extracted with git archive from
the local clone, which stays untouched). Its own src/ is imported, not the venv's
awes_ekf, so the save fix applies. Hardware: AWETrim's Hydra system.yaml. Raw data:
hydraworks/flight_data/FlightData.h5. NOTES sect. 34.

    python run_ekf_hydra.py [--start-min 0] [--end-min 0]   (0 = no limit)

Output: EKF-AWE_52579b9/results/<model>/<model>_2012-06-23.h5, then copied to
AWETrim results/GENETRIX-HYDRA-14M-KCU12/ekf/.
"""

import argparse
import builtins
import importlib.util
import os
import shutil
import sys
import time
from datetime import date
from pathlib import Path

HERE = Path(__file__).resolve().parent
EKF = HERE / "EKF-AWE_52579b9"
ROOT = next(p for p in HERE.parents if (p / "src" / "awetrim").is_dir())
SYSTEM = ROOT / "data" / "GENETRIX-HYDRA-14M-KCU12" / "system.yaml"
FLIGHT_DIR = HERE.parent / "flight_data"
DATE = date(2012, 6, 23)

ap = argparse.ArgumentParser()
ap.add_argument("--start-min", type=int, default=0)
ap.add_argument("--end-min", type=int, default=0)
ap.add_argument("--skip-preprocess", action="store_true")
ap.add_argument("--tag", default="", help="suffix of the copied result file")
a = ap.parse_args()

os.chdir(EKF)
sys.path[:0] = [str(EKF / "src"), str(EKF)]
import awes_ekf  # noqa: E402

assert Path(awes_ekf.__file__).resolve().is_relative_to(EKF), awes_ekf.__file__
from awes_ekf.setup.settings import load_config  # noqa: E402

spec = importlib.util.spec_from_file_location("run_analysis", EKF / "examples" / "run_analysis.py")
ra = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ra)
from data.data_preprocessors import process_hydra_2012_data as pre  # noqa: E402

config = load_config("data/GENETRIX-HYDRA-14M", system_file=SYSTEM)
config["log_filename"] = pre.H5_NAME
# load_config hard-codes kite IMUs [0, 1]; their only use is the postprocess's IMU
# angle offsets. The 2012 XSens is the deficient unit (sect. 33), so none is passed.
config["kite"]["sensor_ids"] = []
run = ra.AnalyzeAweFromCsvLog.__new__(ra.AnalyzeAweFromCsvLog)
run.config_data = config
run.update_configuration_for_execution(DATE.isoformat())
run.log_directory = FLIGHT_DIR
if not a.skip_preprocess:
    pre.process_data(config_data=run.config_data, log_directory=FLIGHT_DIR)

answers = iter([str(a.start_min or ""), str(a.end_min or "")])
builtins.input = lambda prompt="": (print(prompt, end=""), next(answers))[1]
t0 = time.time()
run.run_analysis()
print(f"EKF done in {(time.time() - t0) / 60:.1f} min")

model = config["kite"]["model_name"]
src = EKF / "results" / model / f"{model}_{DATE.isoformat()}.h5"
dst = ROOT / "results" / "GENETRIX-HYDRA-14M-KCU12" / "ekf"
dst.mkdir(parents=True, exist_ok=True)
target = dst / f"{model}_{DATE.isoformat()}{a.tag}.h5"
shutil.copy2(src, target)
print("copied to", target)
