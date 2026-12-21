#!/usr/bin/env bash
# Reproduce the results of the study, from the repository root.
#
#   bash run_all.sh          stage 1, stage-2 checks and analysis (with the stored tuning),
#                            stage-3 evaluation, statistics, figures and tables
#   bash run_all.sh --tune   additionally repeats the APO tuning of the four controllers
#                            (about one hour per controller on a two-core machine)
#
# The figure scripts need pdflatex (Matplotlib pgf backend). All random numbers come from
# fixed seeds; the outputs overwrite the stored results with identical values.
set -euo pipefail
cd "$(dirname "$0")"

PY="python3 -I"
TUNE=0
if [[ "${1:-}" == "--tune" ]]; then TUNE=1; fi

step() { echo; echo "=== $*"; }

step "Stage 1: reference, swing geometry, verification, figures"
$PY scripts/s1_reference_geometry.py
$PY scripts/s1_verify.py
$PY scripts/s1_figures.py

step "Stage 2: optimizer check, contact rate, design comparison on the training set"
$PY scripts/s2_optimizer_check.py
$PY scripts/s2_contact_rate.py
$PY scripts/s2_redesign_prototypes.py
$PY scripts/s2_check_gs_v2.py

if [[ $TUNE -eq 1 ]]; then
    step "Stage 2: APO tuning (20 seeded runs per controller)"
    for c in PID CTC-PID I-LQR GS-I-LQR; do
        $PY scripts/s2_tune.py "$c" apo
    done
fi

step "Stage 2: tuning statistics, final parameters, training-set check and ablation"
$PY scripts/s2_analysis.py

step "Stage 3: evaluation on the test sets, statistics, figures, tables"
$PY scripts/s3_evaluate.py
$PY scripts/s3_stats.py
$PY scripts/s3_figures.py
$PY scripts/s3_tables.py

step "Tables and numbers of stages 1 and 2"
$PY scripts/s4_tables.py

step "Stage 4: design checks of the tuned controllers and additional figures"
$PY scripts/s4_figures.py

step "Done. Checksums of the frozen files (compare with docs/ANALYSIS_PLAN.md):"
sha256sum results/stage2/final_params.json scripts/s3_evaluate.py scripts/s3_stats.py
