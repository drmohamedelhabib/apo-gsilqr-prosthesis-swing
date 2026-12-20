# Design history of the contact-aware controller

This file records how GS-I-LQR reached its final form. Every design decision was made on the
**training conditions only**. No test condition was simulated until the analysis plan had been
approved (see `ANALYSIS_PLAN.md`).

All dates are in December 2026, and times are UTC+03:00.

## 1. Model and reference (stage 1, 20 December)

- **Reference.** The reference was fitted with a Fourier series.
- **Swing geometry.** The swing geometry was calibrated, giving the ground level and the walking
  speed.
- **Verification.** The model passed six verification tests. They are in
  `scripts/s1_verify.py` and `results/stage1/verification.json`.

## 2. First design and first tuning (version 1, 20 December)

**Design.** The first GS-I-LQR had three design points, interpolated by PCHIP on the scheduling
variable:

- σ = 0: free swing;
- σ = 0.5: near the ground;
- σ = 1: linearized with the toe in ground contact.

It had no contact response.

**Training set.** 15 conditions, three of each scenario type. Only one of them produced a foot
contact.

**Fitness.** The mean ITAE plus 10⁻⁵ × feedback effort, with no contact term.

**Result.** All four controllers were tuned with APO (20 runs each). GS-I-LQR reached the same
training fitness as I-LQR, within the resolution of the fitness (0.989 × 10⁻³ against
0.990 × 10⁻³). The parameters are in `results/stage2_v1/final_params.json`. They are used only by
the redesign scripts.

**Bound change.** In this first tuning, the knee integral gain of PID and both integral gains of
CTC-PID ended at their upper search bounds. The bounds of the integral gains were therefore
widened for all later tunings, from 10⁴ to 10⁵ (PID) and from 10⁵ to 10^6.5 (CTC-PID).

## 3. Redesign on the training set (20 December)

**Training set.** Because one contact cannot inform a contact-aware design, the training set was
enlarged to 24 conditions: three each of nominal, pace, device and impact, and 12 of uneven
ground. Three of the 12 bumps reach the nominal foot path. About 28% of the bumps drawn from the
same distribution do so; see `scripts/s2_contact_rate.py`.

**Fitness.** The fitness was revised:

- each scenario type carries one fifth of the weight;
- the effort term uses the feedback torque that the actuators can deliver;
- a contact-impulse term was added (weight 10⁻³).

**Mechanisms compared.** Alternative contact-aware mechanisms were compared with the LQR weights
of the first tuning held fixed, so that only the mechanism differed
(`scripts/s2_redesign_prototypes.py`, `results/stage2_redesign_prototypes.json`). The changes of
training fitness against I-LQR with the same weights were:

| Mechanism | Change of training fitness |
|---|---|
| Version-1 contact design point (in-contact linearization) | +7.8% (harmful) |
| Without that design point (free and near-ground nodes only) | −1.4% |
| Integrator hold while the load cell signals contact | −1.5% (also removes most of the heel-placement error after a catch) |
| Compliant contact gains, separate near-ground weights | 0.1–1%, no benefit |
| Elevating responses added to version 1 | +2.5% to +24% |
| Knee flexion of 2–8° added to the structure without the contact design point and with the hold | a further 0.5–1.1% improvement |
| Feedback keeping a 4 cm toe-clearance margin over the nominal ground | removes almost all contact, but changes the gait (nominal RMS deviation 0.14 → 1.8°) |

**Conclusion.** With realistic actuator limits, feedback cannot prevent a catch on an unseen
obstacle; it can only shape the recovery.

## 4. Version 2 (20 December)

**Structure.**

- Two design points (free swing and near the ground), scheduled on max(s_clear, s_load).
- On a detected contact: an integrator hold and a knee flexion.
- A tuned release time and a tuned flexion amplitude: 9 parameters in total.

**Intermediate version.** An 8-parameter version without the knee flexion was tuned first. When
the extended comparison showed the benefit of the knee flexion, the 9-parameter version was tuned
and the 8-parameter version was set aside.

**Final tuning.** PID, CTC-PID and I-LQR were tuned with the same final training set and fitness.
Their design did not change from version 1.

**Check.** With equal node gains and the contact response switched off, GS-I-LQR reproduces
I-LQR exactly (`scripts/s2_check_gs_v2.py`).

## 5. Analysis plan and evaluation (20 December)

- **Freeze.** The analysis plan was approved at 23:55, and the files listed in `ANALYSIS_PLAN.md`
  were frozen.
- **Evaluation.** The test-set evaluation and the statistical analysis were then run once, as
  planned.
- **After the evaluation.** No controller, parameter or analysis choice was changed.
