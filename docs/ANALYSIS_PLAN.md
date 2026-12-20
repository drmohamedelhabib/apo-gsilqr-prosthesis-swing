# Analysis plan of the test-set evaluation (pre-specified)

The authors approved this plan on **20 December 2026 at 23:55 (UTC+03:00)**. No test condition had
been simulated at that time. The tuned parameters, the evaluation and statistics scripts, and the
model code were frozen at approval, and their SHA-256 checksums were recorded (see below).

The test-set evaluation was then carried out exactly as planned. There were no deviations from the
plan.

## Plan

1. **Controllers.**
   - The four tuned controllers (PID, CTC-PID, I-LQR, GS-I-LQR), with their parameters frozen.
   - For a secondary analysis, three ablations of the tuned GS-I-LQR, each without one component:
     - without the integrator hold;
     - without scheduling (near-ground gain set equal to the free-swing gain);
     - without the knee-flexion response.
2. **Test sets.**
   - Five scenario types: nominal, walking pace, uneven ground, device variation and impact.
   - 250 trials of each type, drawn independently from the same distributions as the training
     set but with new seeds.
   - Every trial is run with every controller on the same plant, terrain, pulse and sensor noise
     (paired design).
3. **Sample size.**
   - Design values: a two-sided α = 0.05/3 (Holm, three comparisons) and 90% power to detect a
     standardized paired difference of 0.25.
   - Under these values the paired t-test needs 220 pairs.
   - Allowing for the 0.955 efficiency of the Wilcoxon signed-rank test gives 231 pairs.
   - 250 trials are used.
4. **Outcomes.**
   - *Primary:* joint tracking RMSE (mean of hip and knee, degrees).
   - *Key secondary for uneven ground:* contact impulse.
   - *Other secondary, continuous:* ITAE, minimum foot clearance, peak contact force, knee-stop
     torque, peak hip and knee torque, control effort, time at the torque limit, and heel placement
     error at the end of swing.
   - *Binary:*
     - scuff: any foot contact;
     - trip: a contact during which the forward velocity of the toe or heel along the ground falls
       below 0.1 m/s.
5. **Contact subgroup.**
   - Definition: the uneven-ground trials whose bump reaches the nominal foot path.
   - This is a property of the trial, computed before simulation, so the subgroup is the same for
     every controller.
   - Expected size: about 28% of the trials, roughly 70.
6. **Tests.**
   - Within each scenario, a Friedman test across the four controllers. It is followed by Wilcoxon
     signed-rank tests of GS-I-LQR against each baseline, with Holm correction over the three
     comparisons.
   - Binary outcomes: Cochran's Q test and exact McNemar tests, with the same correction.
   - Ablations: Wilcoxon signed-rank tests of GS-I-LQR against each ablation (Holm over three).
     They cover the primary outcome and the contact impulse, in the uneven-ground scenario and in
     its contact subgroup.
   - α = 0.05.
7. **Estimates.**
   - Medians with bootstrap 95% confidence intervals (10,000 resamples, fixed seed).
   - Hodges–Lehmann paired differences.
   - Matched-pairs rank-biserial effect sizes.
8. **Failures.** A diverged trial is ranked worse than any completed trial and is reported. No
   trial is excluded.

## Approval record: frozen files

The SHA-256 checksums below were recorded at approval. Every file listed is part of this
repository and is unchanged since approval.

```
5385aea22f8d29d8786cdbe6d32c27dae72c7cd733168c9c11dc2bf4f5ec2e03  results/stage2/final_params.json
3505d18c4bf5248ac8f576739cf3a796a6df326a3f4f8250fc99ea7d82e0f98c  scripts/s3_evaluate.py
cd205fed5db2f31133f4bca91767fef7f75eda34a02a44a921275c0e0b200814  scripts/s3_stats.py
dbbbd83907cee0da006a155bbcd9169a413ac947b0daa8a52350ba2319249458  scripts/s2_contact_rate.py
e784e1f2a6029e7ce4b0ca924ebd5e3824e635d9e2b2599d7948f81253ab28ba  src/gsilqr/__init__.py
d73ae64d7b0cb44670e2b382da7db03038c9cbdf82d5f14fc38fb325d4a4d115  src/gsilqr/apo.py
f8bd849adb05b3e52d98d32649837f21e07b95cbb666e48315a2ac5f6dff7f28  src/gsilqr/controllers.py
038cf72f2cf987b755a7044f56f74043ac83391af5fe950106cfa82e18a3b22b  src/gsilqr/lqr.py
528af77c9097722fbef4ea33ff1ccb5b6609f4619b3903a58f0207006acb4d2e  src/gsilqr/model.py
f1b3821b189b7a1fc43a7a830bd7df5b071f4f73c6f2348a41f178e772a7ac33  src/gsilqr/params.py
4586fa7f4f58a3c353c690bf8803a3dea396d9c067d99fa7a592cdc353ee685c  src/gsilqr/reference.py
78859a5a400a8cdf8d060084ae28e5fca99a09ebdd3dd79dcbc32ac66ecba78a  src/gsilqr/scenarios.py
35ea83cf10c05b383919268d27047f7e1dfe6841746d3080f02a80935a341b71  src/gsilqr/sensors.py
80d9e2cfdd819581223adc4d40b6f9dcee1fa77b8377f829422c5fd6ae04758d  src/gsilqr/simulate.py
4aa9cd8c6a3b2b1bbd17a4c23ac58933f277a9d40e60b3e0013efe54fcf51380  src/gsilqr/tuning.py
```

The approval record also lists two files that are not part of this repository:

- the internal project report in which the plan was written (the plan is reproduced in full
  above);
- a source module that is not used by any script of this repository.

To check the files, run from the repository root:

```
sha256sum results/stage2/final_params.json scripts/s3_evaluate.py scripts/s3_stats.py \
          scripts/s2_contact_rate.py src/gsilqr/*.py
```

## Notes on the analysis as run

- **HL intervals.** The Hodges–Lehmann differences are reported with distribution-free 95%
  confidence intervals computed from the Walsh averages, as in `scripts/s3_stats.py`.
- **Size of the contact subgroup.** It contains 71 of the 250 uneven-ground trials (28.4%).
- **Failures.** None of the 8,750 simulations diverged.
