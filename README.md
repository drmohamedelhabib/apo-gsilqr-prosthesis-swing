# APO-tuned contact-aware integral LQR for a powered hip–knee prosthesis in swing

Code, data and results of the simulation study

> Mohammad, A., Elhabib, M. O., and Aly, A. A. *Artificial Protozoa Optimizer-Tuned Contact-Aware
> Gain-Scheduled Integral LQR for Swing-Phase Control of a Powered Hip–Knee Prosthesis under
> Foot–Ground Contact and Disturbances.* Submitted to the Journal of Disability Research.

The repository contains everything needed to reproduce every number, table and figure of the
paper:

- a planar model of a powered hip–knee prosthesis in swing;
- four swing-phase controllers:
  - PID;
  - computed-torque PID (CTC-PID);
  - fixed-gain integral LQR (I-LQR);
  - the contact-aware gain-scheduled integral LQR (GS-I-LQR);
- a Python implementation of the Artificial Protozoa Optimizer (APO);
- the training and test conditions, the tuning, the evaluation and the statistical analysis;
- the digitized input data and all results;
- a [step-by-step protocol](docs/PROTOCOL.md), the [analysis plan](docs/ANALYSIS_PLAN.md) and a
  [data dictionary](docs/DATA_DICTIONARY.md) that describes every file and field.

## Overview of the study

| Item | Description |
|---|---|
| Model | Planar thigh and shank–foot bodies with segment parameters from Winter (2009) for a 75 kg, 1.75 m adult. Includes Hunt–Crossley heel and toe contact on uneven ground with smoothed Coulomb friction, joint friction, and knee stops at 0° and 120°. Actuator limits are 75/60 N·m with a 5 ms lag. Sensors: 14-bit encoders with noise, 40 Hz Butterworth velocity filter, load cell. The controller runs at 1 kHz with zero-order hold; the plant is integrated with RK4 at 0.5 ms. |
| Reference | Normal-walking hip and shank angles digitized from Bazargan-Lari et al. (2015), based on Ounpuu (1994). Fitted with a 6-harmonic Fourier series (period 1.530 s); swing is 60–100% of the gait cycle. |
| Controllers | PID, CTC-PID, I-LQR and GS-I-LQR, with a common rigid-body feedforward and conditional anti-windup. GS-I-LQR schedules its gains on the estimated foot clearance and the measured load. On a detected contact it holds its integrator and flexes the knee. |
| Tuning | APO with population 50 and 100 iterations, 20 seeded runs (seeds 9001–9020) per controller, on 24 training conditions (Latin hypercube, seed 12345). |
| Evaluation | 5 scenario types × 250 independent test trials. Every trial is simulated with every controller (paired design), plus three ablations of GS-I-LQR. |
| Statistics | Pre-specified: Friedman test; Wilcoxon signed-rank tests with Holm correction; Hodges–Lehmann differences; bootstrap CIs; rank-biserial effect sizes; Cochran's Q and exact McNemar tests. |

The analysis plan was approved before any test condition was simulated. The plan and the
checksums of the frozen files are in [`docs/ANALYSIS_PLAN.md`](docs/ANALYSIS_PLAN.md).

## Requirements

- Python 3.13 (tested with 3.13.18);
- NumPy 2.5.3, SciPy 1.18.1 and Matplotlib 3.11.2, all listed in `requirements.txt`:

  ```
  python3 -m pip install -r requirements.txt
  ```

- for the figure scripts only, a LaTeX installation with `pdflatex`, because Matplotlib's `pgf`
  backend sets the text in the figures.

No other software is needed.

## Reproducing the results

Run every script from the repository root.

**Main results.** `run_all.sh` regenerates the reference, the verification, the evaluation on the
test sets, the statistics, the figures and the tables in 3 to 4 minutes. It starts from the stored
tuning results in `results/stage2/`:

```
bash run_all.sh
```

**Tuning.** Tuning is the expensive step, 1 to 1.6 hours per controller (20 runs × 5,050 evaluations
× 24 training simulations). To repeat it before the evaluation, run:

```
bash run_all.sh --tune
```

This moves the stored tuning results to `results/stage2/stored_tuning/` and writes new ones.

**Comparing with the stored results.** Work in a copy of the repository, then run:

```
python3 -I scripts/compare_results.py <original> <copy>
```

**What to expect.** All random numbers come from fixed seeds. On the tested software versions, with the
numerical settings that `run_all.sh` applies (OpenBLAS kernels for AVX2, one thread), the regenerated
data, result and table files are identical to the stored ones, and the 80 repeated tuning runs return the
stored parameters and fitness histories exactly. Other settings, processors or library versions change
the last digits of some results. The step-by-step protocol, with the expected outputs and checks, is
[`docs/PROTOCOL.md`](docs/PROTOCOL.md); it also gives the settings for running the scripts one by one.

The per-trial outcomes are stored compressed, as `results/stage3/test_metrics.json.gz`, because
of their size. `gunzip -k` restores `test_metrics.json`, which `scripts/s3_evaluate.py` also
regenerates exactly (see [`results/stage3/README.md`](results/stage3/README.md)).

### Scripts, in order

| Script | Purpose | Main outputs |
|---|---|---|
| `scripts/s1_reference_geometry.py` | Fourier fit of the reference, ground level, walking speed, swing geometry | `data/processed/`, `results/stage1/reference_geometry.json` |
| `scripts/s1_verify.py` | Six verification tests of the model | `results/stage1/verification.json` |
| `scripts/s1_sensors.py` | Errors and delay of the simulated sensors on the nominal swing | `results/stage1/sensors.json` |
| `scripts/s1_figures.py` | Figures of the reference, geometry, torques and verification | `figures/stage1/` |
| `scripts/s2_optimizer_check.py` | APO against random search on standard test functions | `results/stage2_optimizer_check.json` |
| `scripts/s2_contact_rate.py` | How often a bump reaches the nominal foot path | `results/stage2_contact_rate.json` |
| `scripts/s2_redesign_prototypes.py` | Contact-aware mechanisms compared on the training set | `results/stage2_redesign_prototypes.json` |
| `scripts/s2_check_gs_v2.py` | GS-I-LQR reduces exactly to I-LQR; training-set ablations | `results/stage2_gs_v2_checks.json` |
| `scripts/s2_tune.py`, `scripts/s2_merge_parts.py` | APO tuning (20 runs per controller) | `results/stage2/tuned_*_apo.json` |
| `scripts/s2_analysis.py` | Tuning statistics, final parameters, training-set check and ablation | `results/stage2/final_params.json`, `results/stage2/stage2_summary.json`, `figures/stage2/` |
| `scripts/s3_evaluate.py` | Evaluation on the 1,250 test trials | `results/stage3/test_*.json`, `results/stage3/example_*.json` |
| `scripts/s3_stats.py` | Pre-specified statistical analysis | `results/stage3/test_stats.json` |
| `scripts/s3_figures.py` | Figures of the test results | `figures/stage3/` |
| `scripts/s3_tables.py` | Tables and macros of the test results, full CSV summary | `results/stage3/tables/`, `results/stage3/test_summary.csv` |
| `scripts/s4_tables.py` | Tables and macros of stages 1 and 2 | `results/tables/` |
| `scripts/s4_figures.py` | Design checks of the tuned LQR controllers (closed-loop poles, frozen scheduling), gain table, additional figures | `results/stage4_design_checks.json`, `results/tables/rows_gains.tex`, `results/tables/numbers_design.tex`, `figures/stage4/` |
| `scripts/compare_results.py` | Compares regenerated results with a reference copy | report on the screen |

### Where each figure and table of the paper comes from

| Paper | Source |
|---|---|
| Figure 2 (reference) | `figures/stage1/figS1_reference.pdf` |
| Figure 4 (swing geometry) | `figures/stage1/figS2_swing_geometry.pdf` |
| Figure 5 (uneven-ground scenario) | `figures/stage4/fig_scenarios.pdf` |
| Figure 7 (scheduling of GS-I-LQR) | `figures/stage4/fig_scheduling.pdf` |
| Figure 8 (tuning) | `figures/stage2/figS5_tuning.pdf` |
| Figure 9 (closed-loop poles and gains) | `figures/stage4/fig_tuned_gains.pdf` |
| Figure 10 (primary outcome) | `figures/stage3/fig_primary.pdf` |
| Figure 11 (paired differences of the primary outcome) | `figures/stage4/fig_forest.pdf` |
| Figure 12 (contact subgroup) | `figures/stage3/fig_contact.pdf` |
| Figure 13 (contact impulse and contact response) | `figures/stage4/fig_contact_trial.pdf` |
| Figure 14 (ablation) | `figures/stage3/fig_ablation.pdf` |
| Figure 15 (representative trials) | `figures/stage3/fig_examples.pdf` |
| Supplementary Figures S1–S3 | `figures/stage1/figS3_nominal_torque_speed.pdf`, `figures/stage1/figS4_verification.pdf`, `figures/stage2/figS6_training_catch.pdf` |
| Tables 2 and 6, Supplementary Tables S1–S8 | `results/tables/` (written by `scripts/s4_tables.py`) |
| Table 7 (state-feedback gains) | `results/tables/rows_gains.tex` (written by `scripts/s4_figures.py`) |
| Tables 8–12 | `results/stage3/tables/` (written by `scripts/s3_tables.py`) |

Tables 1 and 3–5 (literature, scenario types, numerical settings and seeds, key resources) are part
of the text. The secondary outcomes of the scenarios without contact are not shown in the paper; they
are in `results/stage3/test_summary.csv`, and `figures/stage4/fig_secondary.pdf` and
`results/stage3/tables/stage3_secondary_rows.tex` summarize them.

Figures 1, 3 and 6 are schematic diagrams drawn in LaTeX for the manuscript. The design checks
reported with Figures 7, 9 and 13 (closed-loop poles, frozen-scheduling stability, contact
response in one trial, effect of load-cell noise on the contact signal) are stored in
`results/stage4_design_checks.json`.

## Repository layout

```
src/gsilqr/     model, sensors, scenarios, simulator, controllers, LQR design, APO, tuning set-up
scripts/        stage 1 (reference, verification), stage 2 (tuning), stage 3 (evaluation, statistics),
                stage 4 (tables, design checks and additional figures)
data/raw/       digitized reference curves: time (s), angle (rad); the knee file is the shank angle
data/processed/ fitted reference (Fourier coefficients) and the sampled swing trajectory
results/        all results, by stage; results/stage2_v1 holds the parameters of the first design
figures/        figures, by stage
docs/           protocol, analysis plan with approval record, data dictionary, design history
```

## Results in brief

- **Against PID and CTC-PID.** GS-I-LQR tracked the reference better than both in all five
  scenarios.
- **Against I-LQR, without contact.** GS-I-LQR was equivalent to I-LQR (differences below 0.002°).
- **Against I-LQR, after contact.** In the 71 trials whose bump reached the foot path, GS-I-LQR
  tracked worse than I-LQR (median RMSE 0.853° against 0.539°). It had a lower contact impulse
  than every baseline, needed less effort than I-LQR, and drove the knee into its extension stop
  in 6 trials instead of 23.
- **Catches.** No controller prevented the foot from catching on bumps in its path.

The details are in the paper and in `results/stage3/test_summary.csv`.

## Licence

- **Code:** MIT licence (`LICENSE`).
- **Data and results** (`data/`, `results/`, `figures/`): Creative Commons Attribution 4.0
  International (CC BY 4.0), see `data/LICENSE`.

The digitized curves are derived from the published figures of Bazargan-Lari et al. (2015). Cite
that source when you reuse them.

## Citation

Please cite the paper and the archived version of this repository; `CITATION.cff` gives the metadata.

- Code, data, results and protocol, version 1.2.0: <https://doi.org/10.5281/zenodo.25615137>

## Contact

- Alsharef Mohammad, M.alsharef@tu.edu.sa
- Mohamed O. Elhabib, osman@graduate.utm.my

## Funding

This work was funded by the King Salman Center for Disability Research through Research Group
Number KSRG-2026-100.
