# Protocol: reproducing the simulation study of an APO-tuned contact-aware integral LQR for a powered hip–knee prosthesis

## Purpose

This protocol regenerates every result of the study from the digitized input data:

- the reference trajectory and the swing geometry;
- the verification of the prosthesis model;
- the tuning of the four controllers with the Artificial Protozoa Optimizer (APO);
- the evaluation on 1,250 test trials;
- the pre-specified statistical analysis;
- the design checks of the tuned controllers;
- all figures and tables.

At each step it gives the expected output and a check.

## Materials

**Hardware.** Any computer that runs Python 3.13. The study used a Linux machine (Ubuntu 24.04)
with two cores of an Intel Xeon processor at 2.1 GHz, 8 GB of memory and no GPU.

**Software.**

| Software | Version used | Identifier |
|---|---|---|
| Python | 3.13.18 | RRID:SCR_008394 |
| NumPy | 2.5.3 | RRID:SCR_008633 |
| SciPy | 1.18.1 | RRID:SCR_008058 |
| Matplotlib | 3.11.2 | RRID:SCR_008624 |
| LaTeX with pdflatex | TeX Live 2023; any recent distribution works | — |

LaTeX is needed only for the figures (Matplotlib `pgf` backend).

**Input data.** Normal-walking hip and shank angles, digitized with
[PlotDigitizer](https://plotdigitizer.com) from the published curves of Bazargan-Lari et al. (2015),
which are based on Ounpuu (1994).

| File | Content |
|---|---|
| `data/raw/hip_digitized.csv` | 125 points: time (s), hip angle (rad) |
| `data/raw/knee_digitized.csv` | 132 points: time (s), shank angle from the vertical (rad) |

**Code.** This repository: <https://github.com/drmohamedelhabib/apo-gsilqr-prosthesis-swing>. Version 1.2.0
is archived at <https://doi.org/10.5281/zenodo.25615137>.

All files and their fields are described in [`DATA_DICTIONARY.md`](DATA_DICTIONARY.md).

## Before you start

1. Clone or download the repository and open a terminal in its root folder.
2. Install the Python packages:

   ```
   python3 -m pip install -r requirements.txt
   ```

3. Fix the numerical settings of the linear-algebra library. `run_all.sh` does this by itself; set
   them by hand if you run the scripts one by one:

   ```
   export OPENBLAS_CORETYPE=Haswell
   export OPENBLAS_NUM_THREADS=1
   ```

4. Run every command from the repository root. The flag `-I` isolates Python from user site
   packages.

**Numerical settings.** NumPy and SciPy use the library OpenBLAS, which selects its kernels
according to the processor and, by default, uses all cores. Different kernels round the last digit
differently. The two settings above fix the kernels and the number of threads, so that repeated runs
give identical files. They need an x86-64 processor with AVX2 instructions. Step 16 reports
what happens without them.

**Overwriting.** Every script except `s2_tune.py` overwrites its stored outputs. To compare a fresh
run with the stored results, work in a copy of the repository and compare the two folders afterwards
(step 16).

## Procedure

### Stage 1: reference and model (about 1 min)

**Step 1. Fit the reference and compute the swing geometry.**

```
python3 -I scripts/s1_reference_geometry.py
```

Outputs:

- `data/processed/reference.json`;
- `data/processed/reference_swing.csv`;
- `results/stage1/reference_geometry.json`.

Checks:

- one point in each input file was out of time order and is sorted;
- 6 harmonics are selected by 10-fold cross-validation (RMSE 0.60° hip, 0.56° shank);
- period 1.530 s;
- walking speed 0.846 m/s;
- minimum toe clearance 1.56 cm at 76.4% of the cycle;
- peak swing torques 21.7 N·m (hip) and 9.2 N·m (knee).

**Step 2. Verify the model and check the simulated sensors.**

```
python3 -I scripts/s1_verify.py
python3 -I scripts/s1_sensors.py
```

Outputs: `results/stage1/verification.json` and `results/stage1/sensors.json`.

Checks:

- inverse and forward dynamics agree to about 1.8 × 10⁻¹³ rad/s²;
- relative energy drift of the passive model 5.5 × 10⁻¹² at the 0.5 ms step;
- linearization-error slopes of 2.00;
- closed-loop step-size convergence within 5.0 × 10⁻⁴° at 0.5 ms;
- collision test: restitution ≥ 0.9997 without damping;
- sensors on the nominal swing: RMS angle error 0.012°, velocity estimate delayed by 6 ms with an RMS
  error of 6.9°/s.

**Step 3. Draw the stage-1 figures.**

```
python3 -I scripts/s1_figures.py
```

Output: `figures/stage1/`.

### Stage 2: optimizer check, design checks and tuning

**Step 4. Check the APO implementation on test functions** (a few seconds).

```
python3 -I scripts/s2_optimizer_check.py
```

Output: `results/stage2_optimizer_check.json`.

Check: the median final errors over 30 runs are below those of random search:

| Function | APO | Random search |
|---|---|---|
| Sphere | 0.426 | 1952 |
| Rosenbrock | 40.4 | 2.29 × 10⁵ |
| Rastrigin | 4.02 | 39.1 |
| Ackley | 0.502 | 14.6 |

**Step 5. Contact rate of the uneven-ground scenario.**

```
python3 -I scripts/s2_contact_rate.py
```

Output: `results/stage2_contact_rate.json`.

Check: 28% of 4,000 bumps reach the nominal foot path, and 3 of the 12 training bumps do.

**Step 6. Contact-aware mechanisms on the training set.**

```
python3 -I scripts/s2_redesign_prototypes.py
```

Output: `results/stage2_redesign_prototypes.json`.

This step uses only training conditions.

**Step 7. Reduction and ablation checks of GS-I-LQR.**

```
python3 -I scripts/s2_check_gs_v2.py
```

Output: `results/stage2_gs_v2_checks.json`.

Check: with equal node gains and the contact response switched off, GS-I-LQR reproduces I-LQR
(largest metric difference about 3 × 10⁻¹¹).

**Step 8 (optional; 1 to 1.6 hours per controller). Tune the controllers with APO.**

`s2_tune.py` skips a job whose result file already exists. To repeat the tuning, first move the
stored files aside (`bash run_all.sh --tune` does this by itself):

```
mkdir results/stage2/stored_tuning
mv results/stage2/tuned_*_apo*.json results/stage2/stored_tuning/
```

Then run the jobs. Two of them can run at the same time on two cores:

```
python3 -I scripts/s2_tune.py CTC-PID apo
python3 -I scripts/s2_tune.py I-LQR apo
python3 -I scripts/s2_tune.py GS-I-LQR apo
python3 -I scripts/s2_tune.py PID apo 0:10
python3 -I scripts/s2_tune.py PID apo 10:20
python3 -I scripts/s2_merge_parts.py PID apo 0:10 10:20
```

Output: `results/stage2/tuned_<controller>_apo.json`.

Settings:

- 20 runs with seeds 9001–9020;
- population 50 and 100 iterations (5,050 evaluations per run);
- each evaluation simulates the 24 training conditions.

The runs are checkpointed and can be resumed.

**Job sizes and rounding.** `0:10` and `10:20` are the first and the last ten of the 20 runs. The
runs of a job are evaluated in one batch, and the size of the batch changes the last digit of some
fitness values. The search amplifies such differences: they change which candidate is kept, and from
there on the run follows a different path. Exact repetition therefore needs the job sizes above, which
are those of the study, together with the numerical settings given under "Before you start". For
example, the best CTC-PID run ends at a fitness of 2.797 × 10⁻³ in the job of 20 runs, and at
2.848 × 10⁻³ if the same seed (9012) is run alone. Both values lie within the spread of the 20 runs.
The evaluation (steps 9 to 15) does not depend on this, because it starts from the stored tuned
parameters.

Check: the best training fitness (× 10⁻³) is 4.474 (PID), 2.797 (CTC-PID), 2.346 (I-LQR) and
2.277 (GS-I-LQR).

If you skip this step, the stored tuning results are used.

**Step 9. Tuning statistics, final parameters, training-set check and ablation.**

```
python3 -I scripts/s2_analysis.py
```

Outputs:

- `results/stage2/final_params.json`;
- `results/stage2/training_conditions.json`;
- `results/stage2/stage2_summary.json`;
- `figures/stage2/`.

Check: the SHA-256 checksum of `results/stage2/final_params.json` equals the one in
`docs/ANALYSIS_PLAN.md` (`5385aea2…`).

### Stage 3: evaluation and statistics (about 1–2 min)

**Step 10. Evaluate the tuned controllers on the test sets.**

```
python3 -I scripts/s3_evaluate.py
```

Outputs: `results/stage3/test_conditions.json`, `test_metrics.json`, `test_subgroups.json` and
`example_*.json`.

The repository stores `test_metrics.json` compressed as `test_metrics.json.gz`. To use the stored
file without running this step, restore it with:

```
gunzip -k results/stage3/test_metrics.json.gz
```

What it simulates:

- 5 scenario types × 250 trials;
- every trial with the four controllers and the three ablations of GS-I-LQR, 8,750 simulations
  in total.

Checks:

- no simulation diverges;
- the contact subgroup contains 71 of the 250 uneven-ground trials.

**Step 11. Run the pre-specified statistical analysis.**

```
python3 -I scripts/s3_stats.py
```

Output: `results/stage3/test_stats.json`.

Check: the median tracking RMSE in the nominal scenario is 0.2802° (PID), 0.1504° (CTC-PID),
0.1436° (I-LQR) and 0.1441° (GS-I-LQR).

**Step 12. Figures of the test results.**

```
python3 -I scripts/s3_figures.py
```

Output: `figures/stage3/`.

**Step 13. Tables of the test results and full summary.**

```
python3 -I scripts/s3_tables.py
```

Outputs: `results/stage3/tables/` and `results/stage3/test_summary.csv`.

The CSV lists every outcome, scenario and comparison.

**Step 14. Tables and numbers of stages 1 and 2.**

```
python3 -I scripts/s4_tables.py
```

Output: `results/tables/`.

**Step 15. Design checks and additional figures** (about 15 s).

```
python3 -I scripts/s4_figures.py
```

This step needs `results/stage3/test_metrics.json` (written by step 10, or restored with
`gunzip -k`).

Outputs:

- `results/stage4_design_checks.json`;
- `results/tables/rows_gains.tex` and `results/tables/numbers_design.tex`;
- `figures/stage4/` (uneven-ground scenario, scheduling, closed-loop poles and gains, paired
  differences, contact response, effort and heel placement).

Checks:

- closed-loop poles of the three design models between 15 and 48 rad/s, damping ratio at least
  0.49;
- with the scheduling variable frozen, every closed-loop eigenvalue at 81 poses of the swing and
  21 values of the scheduling variable has a real part of at most −6.7 s⁻¹;
- the re-simulated representative contact trial (trial 54) equals the stored one;
- the re-simulated GS-I-LQR test trials equal the stored ones; without contact, load-cell noise
  raises the contact signal to at most 0.012.

**Step 16. Compare with the stored results.** If you worked in a copy, compare it with the
original repository:

```
python3 -I scripts/compare_results.py <original> <copy>
```

The script compares every file in `data/` and `results/` and reports the largest relative change of
the numbers in files that differ. `test_metrics.json` is compared with the stored
`test_metrics.json.gz` (SHA-256 of the decompressed file: `70c2510b…`, see
`results/stage3/README.md`).

What to expect:

| Run | Result of the comparison |
|---|---|
| `run_all.sh` in a new Python environment with the packages of `requirements.txt`, in a copy that holds only the code, the raw data and the stored tuning results | all data, result and table files identical |
| the tuning jobs of step 8, run two at a time (80 runs, 9.7 million simulations), followed by the other steps | every tuning run returns the stored parameters and the stored fitness history exactly; only the recorded computing times differ |
| `run_all.sh` on a processor without AVX-512 instructions (emulated by switching them off in NumPy) | all tables identical; test results equal to within 2 parts in 10¹⁰ |
| scripts run without the two OpenBLAS settings | one printed digit changes: the upper confidence limit of the difference GS-I-LQR − I-LQR in the impact scenario is −0.000813° instead of −0.000814° |

The figure PDFs differ only in their embedded creation dates and render identically.

### Shortcut

`bash run_all.sh` runs steps 1–7 and 9–15 in 3 to 4 minutes on two cores.
`bash run_all.sh --tune` includes step 8 and takes four to six hours.

## Notes

- **Seeds.**
  - Cross-validation folds of the reference fit: 0.
  - Model verification: 20261220. Sensor check: 1.
  - APO check on test functions: 1000–1029.
  - Contact-rate check: 777.
  - Training conditions: 12345 + 101 × index of the scenario type (0 to 4).
  - Tuning runs: 9001–9020.
  - Resolution of the fitness: 7.
  - Test conditions: 2026·1000 + 17 × (index + 1).
  - Sensor noise: one seed per condition, stored with the condition.
  - Bootstrap: 1234 + index of the controller (0 to 3), and 4321 for the ablations
    (`scripts/s3_stats.py`).
- **Random number generators.** NumPy `default_rng` (PCG64) for everything except the bootstrap, which
  passes its seed to the `random_state` argument of `scipy.stats.bootstrap`.
- **Frozen files.** `docs/ANALYSIS_PLAN.md` contains the analysis plan and the checksums of the
  frozen files; `docs/DESIGN_HISTORY.md` contains the design history.
- **Other software versions.** Other versions of NumPy or SciPy may change the last digits of
  some results through floating-point differences, but should not change any conclusion.
