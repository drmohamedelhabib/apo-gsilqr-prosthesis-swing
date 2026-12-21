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

**Hardware.** Any computer that runs Python 3.13. The study used a Linux machine with two CPU
cores and no GPU.

**Software.**

| Software | Version used | Identifier |
|---|---|---|
| Python | 3.13.18 | RRID:SCR_008394 |
| NumPy | 2.5.3 | RRID:SCR_008633 |
| SciPy | 1.18.1 | RRID:SCR_008058 |
| Matplotlib | 3.11.2 | RRID:SCR_008624 |
| LaTeX with pdflatex | any recent distribution | — |

LaTeX is needed only for the figures (Matplotlib `pgf` backend).

**Input data.** Normal-walking hip and shank angles, digitized with PlotDigitizer from the
published curves of Bazargan-Lari et al. (2015), which are based on Ounpuu (1994).

| File | Content |
|---|---|
| `data/raw/hip_digitized.csv` | 125 points: time (s), hip angle (rad) |
| `data/raw/knee_digitized.csv` | 132 points: time (s), shank angle from the vertical (rad) |

**Code.** This repository: <https://github.com/drmohamedelhabib/apo-gsilqr-prosthesis-swing>.

## Before you start

1. Clone or download the repository and open a terminal in its root folder.
2. Install the Python packages:

   ```
   python3 -m pip install -r requirements.txt
   ```

3. Run every command from the repository root. The flag `-I` isolates Python from user site
   packages.

**Overwriting.** Every script overwrites its stored outputs. To compare a fresh run with the
stored results, work in a copy of the repository and compare the two folders afterwards (step 16).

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

**Step 2. Verify the model.**

```
python3 -I scripts/s1_verify.py
```

Output: `results/stage1/verification.json`.

Checks:

- inverse and forward dynamics agree to about 1.8 × 10⁻¹³ rad/s²;
- relative energy drift of the passive model 5.5 × 10⁻¹² at the 0.5 ms step;
- linearization-error slopes of 2.00;
- closed-loop step-size convergence within 5.0 × 10⁻⁴° at 0.5 ms;
- collision test: restitution ≥ 0.9997 without damping.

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

**Step 8 (optional; about one hour per controller on two cores). Tune the controllers with APO.**

```
python3 -I scripts/s2_tune.py PID apo
python3 -I scripts/s2_tune.py CTC-PID apo
python3 -I scripts/s2_tune.py I-LQR apo
python3 -I scripts/s2_tune.py GS-I-LQR apo
```

Output: `results/stage2/tuned_<controller>_apo.json`.

Settings:

- 20 runs with seeds 9001–9020;
- population 50 and 100 iterations (5,050 evaluations per run);
- each evaluation simulates the 24 training conditions.

The runs are checkpointed and can be resumed.

To share one controller between two cores, run the two halves in parallel and merge them. The
runs are independent, so the merged file equals a single job:

```
python3 -I scripts/s2_tune.py PID apo 0:10
python3 -I scripts/s2_tune.py PID apo 10:20
python3 -I scripts/s2_merge_parts.py PID apo 0:10 10:20
```

Check: the best training fitness (× 10⁻³) is 4.474 (PID), 2.797 (CTC-PID), 2.346 (I-LQR) and
2.277 (GS-I-LQR).

If you skip this step, the stored tuning results are used.

**Step 9. Tuning statistics, final parameters, training-set check and ablation.**

```
python3 -I scripts/s2_analysis.py
```

Outputs:

- `results/stage2/final_params.json`;
- `results/stage2/stage2_summary.json`;
- `figures/stage2/`.

Check: the SHA-256 checksum of `results/stage2/final_params.json` equals the one in
`docs/ANALYSIS_PLAN.md` (`5385aea2…`).

### Stage 3: evaluation and statistics (about 1 min)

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
diff -r --brief <copy>/results <original>/results
diff -r --brief <copy>/data <original>/data
```

On the tested software versions, all data, result and table files are identical. The figure PDFs
differ only in their embedded creation dates and render identically.

`test_metrics.json` is stored compressed, so compare the regenerated file with the decompressed
one (SHA-256 `70c2510b…`, see `results/stage3/README.md`).

### Shortcut

`bash run_all.sh` runs steps 1–7 and 9–15 in about 2–3 minutes on two cores.
`bash run_all.sh --tune` includes step 8.

## Notes

- **Seeds.**
  - Training conditions: seed 12345 (plus 101 × the index of the scenario type).
  - Test conditions: seeds 2026·1000 + 17 × (index + 1).
  - Tuning runs: 9001–9020.
  - Contact-rate check: 777.
  - Bootstrap: seeds 1234 + index of the controller, and 4321 for the ablations (`scripts/s3_stats.py`).
- **Frozen files.** The analysis plan and the checksums of the frozen files are in
  `docs/ANALYSIS_PLAN.md`; the design history is in `docs/DESIGN_HISTORY.md`.
- **Other software versions.** Other versions of NumPy or SciPy may change the last digits of
  some results through floating-point differences, but should not change any conclusion.
