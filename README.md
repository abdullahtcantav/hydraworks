# Hydra scripts

These are the scripts I wrote for the Genetrix Hydra 14 m work, the ones listed in Appendix B of the report
*Applying the AWETrim Simulation Pipeline to the Genetrix Hydra 14 m Kite*. They come on top of the AWETrim
examples and are kept out of AWETrim on purpose.

## AWETrim version

All results in the report were made with AWETrim branch `work/hydra`, commit `7eeb6c4`
(<https://github.com/abdullahtcantav/AWETrim/tree/work/hydra>): `develop` at `2bbfdc9` plus the branches of
AWETrim PRs #71, #74, #75, #76 and #77 and the seed-sizing fix of branch `fix/size-seed-curvature`, merged
locally (runs before the depower-band extension: `b8bb503`, the same without that fix). Once these are in
`develop`, `develop` should do.

## Setup

- Put this `hydraworks/` folder in the root of an AWETrim checkout (branch `work/hydra`, see above), next to
  `src/` and `examples/`. The scripts find the AWETrim root by looking for `src/awetrim`.
- Run every script from the AWETrim root with the venv's Python, for example
  `venv/Scripts/python.exe hydraworks/step2_kcu12/run_case.py ...`. Each script's docstring gives its usage.
- The scripts read the kite folders under `data/` (mainly `data/GENETRIX-HYDRA-14M-KCU12/`, the working model
  with the KCU at 12.2 m). Those folders are not in this repository; ask the TU Delft AWE group.
- Results go into subfolders of `hydraworks/` (for example `step2_kcu12/runs/`, `figures/`).
- `figures/style.py` is the plot style from the V3 pilot. Several figure scripts import it.

## By step

- **Step 0 (design import):** the SurfPlan exports of the flown design (V1.5.2) are included:
  `Genetrix Hydra 14m V1.5.2 (Bridle tekenen)_3d.txt`, `..._bridle.txt` and `prof_1.dat` ... `prof_12.dat`.
  Scripts: `run_adapter.py`, `masure_polars.py`, `build_structure.py`, `kcu_side.py`,
  `check_symmetry.py`, `photo_estimate.py`, `sweep_kcu_depth.py`. The Masure polars need the ML models in
  `~/ml_models/masure_lei`. `sweep_kcu_depth.py` also needs an AWETrim v1.0.0 checkout named `AWETrim-v100`
  next to the AWETrim folder (for the old structure converter).
- **Step 1:** `step1/`, `vsm_polar.py`, `check_section_polars.py`, `make_polar_figures.py`;
  `cd_dip/make_nodip.py` makes the kite-folder copies of the C_d-dip sensitivity check (then run
  `step2_kcu12/run_step1.py` and `run_polars.py` on them).
- **Step 2:** `step2_kcu12/` (all the runs in the report; `sweep.py` runs them in parallel), the tip-yaw and
  tube-law plots, `tip_compare/`. `step2/` and the `*_test.py` / `*_sweep.py` scripts in the top folder are
  the first runs with the KCU at 9.5 m and have been superseded.
- **Step 3 diagnostics:** `trim_trace.py`, `moment_budget.py`, `moment_fix_trace.py`, `edge_trace.py`,
  `cp_clamp_check.py`, `residual_probe.py`, `g25_knob.py`.
- **Step 5 (2012 flight data):** `step5/` needs `FlightData.h5` from 4TU
  (doi 10.4121/uuid:5da7126d-e402-4872-87a9-58eaeb3b6b82) in `hydraworks/flight_data/`.
  `ekf/run_ekf_hydra.py` runs EKF-AWE (commit 52579b9) with the Hydra preprocessor and `ekf_config.yaml` under
  `ekf/EKF-AWE_52579b9/`. Copy those two files into an EKF-AWE checkout at that path and apply
  `save_data_pandas3.patch` (needed with pandas 3).
- **Figures:** `figures/make_step<N>_figures.py` make the report figures from the run outputs.

Most of the diagnostic scripts were used once to find the cause of a problem. They are included so the
analysis can be repeated.
