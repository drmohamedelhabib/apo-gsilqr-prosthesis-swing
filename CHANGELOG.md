# Changelog

## 1.2.0 (25 December 2026)

No result has changed. This version closes gaps that appeared when the analysis was rebuilt from the raw
data and the stored tuning results.

- `run_all.sh` creates the output folders and fixes the OpenBLAS settings, on which the last digits of
  the results depend.
- `run_all.sh --tune` now repeats the tuning. Before, `s2_tune.py` found the stored result files and
  skipped every job. The jobs have the same sizes as in the study.
- New script `scripts/s1_sensors.py`, which writes `results/stage1/sensors.json`. The stored file had no
  script; the regenerated values agree with it to 14 digits.
- `scripts/s2_analysis.py` also writes `results/stage2/training_conditions.json`, which only the tuning
  script wrote before.
- New script `scripts/compare_results.py` for comparing regenerated results with the stored ones.
- New file `docs/DATA_DICTIONARY.md`; the protocol documents the numerical settings, all seeds and the
  effect of the job size on the tuning.
- Figure of the representative trials: hip and knee angles added; the last, unfilled sample of the
  records is no longer drawn.
- The figure scripts set the resolution at which Matplotlib simplifies curves (`figure.dpi`). Before, the
  drawn points depended on the default of the installation.
- Figure and table numbers in the README follow the revised manuscript.
- Typing error corrected in the parameter table (`results/tables/rows_params.tex`).
- The complete tuning was repeated: all 80 runs returned the stored parameters and fitness histories
  exactly (`docs/PROTOCOL.md`, step 16).
- Permanent record of the code, data, results and protocol on Zenodo:
  <https://doi.org/10.5281/zenodo.25615137>.
- Walking speed printed with three decimals (0.846 m/s) in `results/tables/numbers_stage1.tex`; the
  simulations always used the unrounded value.

## 1.1.0 (21 December 2026)

- Design checks of the tuned controllers and additional figures (`scripts/s4_figures.py`).
- Title of the study updated.

## 1.0.0 (21 December 2026)

- First public version.
