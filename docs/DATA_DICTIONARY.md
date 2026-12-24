# Data dictionary

This file describes the data and result files of the repository: what each file contains, which
script writes it, and the meaning and unit of its fields. Angles are stored in radians and angular
velocities in rad/s unless a field name or this file says otherwise.

**Conventions**

- Joint order: hip first, knee second (suffixes `_h` and `_k`).
- Hip angle: positive in flexion (thigh forward). Knee angle: positive in flexion, 0 at full extension.
- Time: seconds from toe-off, unless stated otherwise.
- Scenario types, in this order: `nominal`, `pace` (walking pace), `terrain` (uneven ground), `device`
  (device variation), `impact`.
- Controllers: `PID`, `CTC-PID`, `I-LQR`, `GS-I-LQR`; ablations of GS-I-LQR: `GS-I-LQR (no hold)`,
  `GS-I-LQR (no scheduling)`, `GS-I-LQR (no knee flexion)`.

## Input data (`data/raw/`)

Two CSV files without a header, digitized with
[PlotDigitizer](https://plotdigitizer.com) from the published curves of Bazargan-Lari et al. (2015),
which are based on Ounpuu (1994).

| File | Column 1 | Column 2 |
|---|---|---|
| `hip_digitized.csv` (125 points) | time from the start of the record (s), two gait cycles | hip flexion angle (rad) |
| `knee_digitized.csv` (132 points) | time from the start of the record (s), two gait cycles | **shank** angle from the vertical (rad), not the knee angle |

One point in each file is out of time order. The files are kept as digitized; the first script
sorts them.

## Processed reference (`data/processed/`, written by `s1_reference_geometry.py`)

`reference.json`

| Field | Meaning |
|---|---|
| `period` | gait period *T* (s) |
| `coef_hip`, `coef_shank` | Fourier coefficients of the hip and shank angles (rad): a₀, then a₁, b₁, …, a₆, b₆ |
| `knee_floor` | lower bound imposed on the knee angle (rad) |
| `swing_start`, `swing_end` | start and end of swing as fractions of the gait cycle |
| `meta` | fit statistics (cross-validated RMSE per number of harmonics, residuals) and swing geometry |

`reference_swing.csv`: the reference over the swing, sampled every 1 ms. The header names the
columns: time (s), hip and knee angle (rad), velocity (rad/s) and acceleration (rad/s²).

## Conditions (`results/stage2/training_conditions.json`, `results/stage3/test_conditions.json`)

One record per swing condition: 24 training conditions, and 250 test conditions for each scenario
type.

| Field | Meaning | Unit |
|---|---|---|
| `kind` | scenario type | |
| `seed` | seed of the sensor-noise sequence of this condition | |
| `time_scale` | swing duration divided by the nominal one (κ) | |
| `bump_h`, `bump_x`, `bump_w` | height, centre and width of the bump; x is measured in the ground frame from the hip position at toe-off | m |
| `mass_thigh`, `mass_shank` | factors on the mass and inertia of the thigh and the shank–foot | |
| `k_scale` | factor on the contact stiffness | |
| `mu` | friction coefficient of the ground contact | |
| `fric_scale` | factor on the joint friction | |
| `t_act` | actuator time constant | s |
| `pulse_t`, `pulse_d` | start (after toe-off) and duration of the torque pulse | s |
| `pulse_h`, `pulse_k` | hip and knee amplitude of the pulse | N·m |

Fields that a scenario type does not vary keep their nominal values.

## Tuning (`results/stage2/`)

`tuned_<controller>_apo.json`, written by `s2_tune.py`: all 20 APO runs of one controller.
`tuned_PID_apo.json` was merged from the two files `..._runs0-10.json` and `..._runs10-20.json`.

| Field | Meaning |
|---|---|
| `runs`, `ps`, `iters` | number of runs, population size, iterations |
| `run_seeds` | seed of each run |
| `evaluations_per_run` | fitness evaluations per run |
| `w_effort`, `w_contact`, `condition_weights` | weights of the fitness (Equations for *J* in the paper) |
| `lb`, `ub` | search bounds |
| `best_theta_per_run`, `best_J_per_run` | best parameter vector and fitness of each run |
| `history` | best fitness so far, one row per iteration (0 to 100), one column per run |
| `best_run`, `best_theta`, `best_J` | index, parameters and fitness of the best run |
| `elapsed_min` | computing time (min) |

Order of the parameters, all as log₁₀ except the last one of GS-I-LQR:

| Controller | Parameters |
|---|---|
| PID, CTC-PID | K_p hip, K_p knee, K_i hip, K_i knee, K_d hip, K_d knee |
| I-LQR | q_p hip, q_p knee, q_v hip, q_v knee, q_i hip, q_i knee, r_k |
| GS-I-LQR | the seven weights of I-LQR, release time t_rel (s), knee-flexion amplitude (degrees, not log) |

- `final_params.json`: the tuned parameters used in the evaluation (`theta`), with their fitness
  `J` and search bounds. This file was frozen before the evaluation.
- `stage2_summary.json`: tuning statistics, tuned values in physical units, training-set check,
  ablation and sensitivity checks.
- `../stage2_v1/final_params.json`: parameters of the first controller design, used only by
  `s2_redesign_prototypes.py`.

## Test results (`results/stage3/`)

`test_metrics.json.gz` (written by `s3_evaluate.py`, stored compressed): the outcomes of every
simulation, as `scenario type → controller → field → list of 250 values`, in the order of
`test_conditions.json`.

| Field | Meaning | Unit |
|---|---|---|
| `itae_h`, `itae_k` | integral of time-weighted absolute error | rad·s² |
| `ise_h`, `ise_k` | integral of squared error; RMSE = sqrt(`ise` / `dur`) | rad²·s |
| `emax_h`, `emax_k` | largest absolute error | rad |
| `fb_effort` | integral of the squared feedback torque that the actuators can deliver | N²·m²·s |
| `effort` | actuator effort *E* | N²·m²·s |
| `peak_h`, `peak_k` | peak actuator torque | N·m |
| `sat_time` | time with a command at its torque limit | s |
| `min_clear` | smallest clearance of toe and heel above the actual terrain | m |
| `impulse` | contact impulse | N·s |
| `max_fn` | peak normal contact force | N |
| `scuff`, `trip` | 1 if the trial contains a scuff or a trip, otherwise 0 | |
| `knee_stop` | peak torque of the knee extension stop | N·m |
| `end_err_h`, `end_err_k` | absolute angle error at the end of swing | rad |
| `heel_err` | horizontal heel placement error at the end of swing | m |
| `failed` | 1 if the simulation diverged, otherwise 0 (0 in all trials) | |
| `dur` | swing duration of the trial | s |

- `test_subgroups.json`: `depth_cm`, the height of each bump above the nominal foot path (cm), and
  `in_path`, true for the trials of the contact subgroup.
- `test_stats.json` (written by `s3_stats.py`): for each scenario type and for the contact subgroup
  (`terrain_contact`), every outcome with `median` ([median, CI low, CI high] per controller),
  `friedman_p`, and `vs` (GS-I-LQR against each baseline: `p`, `p_holm`, `hl` = [Hodges–Lehmann
  difference, CI low, CI high], `rb` = rank-biserial correlation; tied differences, which occur mainly
  in the time at the torque limit, get consecutive instead of average ranks, which changes `rb` by at
  most 0.006). Binary outcomes have `count`,
  `rate`, `cochran_q`, `cochran_p` and the discordant pairs. `ablation` holds the comparison with
  the three ablations.
- `test_summary.csv` (written by `s3_tables.py`): the same results as one table. Columns: `group`,
  `outcome`, `unit`, `controller`, `n`, `median`, `ci_low`, `ci_high`, `friedman_p`, `comparison`,
  `hl_difference`, `hl_ci_low`, `hl_ci_high`, `p_wilcoxon`, `p_holm`, `rank_biserial`.
- `example_<scenario>.json`: time histories of the representative trial of each scenario type, sampled
  every 1 ms: `q` and `qr` (actual and reference joint angles, rad), `u` (commanded torque, N·m),
  `tau` (actuator torque, N·m), `fn` (normal contact force, N), `clear` (clearance, m), `sigma`
  (scheduling variable of GS-I-LQR). The last sample of each record is not filled and is left out
  of the figures.

## Checks

| File | Content | Written by |
|---|---|---|
| `results/stage1/reference_geometry.json` | fit statistics, ground level, walking speed, swing geometry | `s1_reference_geometry.py` |
| `results/stage1/verification.json` | results of the six verification tests | `s1_verify.py` |
| `results/stage1/sensors.json` | errors and delay of the simulated sensors on the nominal swing | `s1_verify.py` |
| `results/stage2_optimizer_check.json` | APO and random search on four test functions | `s2_optimizer_check.py` |
| `results/stage2_contact_rate.json` | share of random bumps that reach the nominal foot path | `s2_contact_rate.py` |
| `results/stage2_redesign_prototypes.json` | contact-aware mechanisms compared on the training conditions | `s2_redesign_prototypes.py` |
| `results/stage2_gs_v2_checks.json` | reduction of GS-I-LQR to I-LQR, training-set ablation | `s2_check_gs_v2.py` |
| `results/stage4_design_checks.json` | closed-loop poles, frozen-scheduling stability, contact response of one trial, effect of load-cell noise | `s4_figures.py` |

The folders `results/tables/` and `results/stage3/tables/` hold LaTeX table rows and number macros
that the manuscript reads directly.
