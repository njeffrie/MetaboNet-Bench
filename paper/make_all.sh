#!/usr/bin/env bash
# Build every figure and table of the paper (paper/output/floats and paper/output/figures).
# Run from the repository root; inputs and how to produce them: paper/README.md.
#
#   bash paper/make_all.sh
#
# SKIP_DATA=1 skips describe_data (needs the MetaboNet files; the tables then read the
# CSVs already in PAPER_DATA_DIR). SKIP_COMPLEXITY=1 skips the parameter and FLOP count
# (needs the trained models; paper/ablation.py then reads the model_complexity.csv already
# in paper/output).
set -euo pipefail
export OPENBLAS_NUM_THREADS=${OPENBLAS_NUM_THREADS:-1} OMP_NUM_THREADS=${OMP_NUM_THREADS:-1}
PY=${PYTHON:-python}

if [[ ${SKIP_DATA:-0} == 1 ]]; then
    $PY paper/data_description.py main_tab_data_splits supp_tab_datasets_original
else
    $PY paper/data_description.py
fi
if [[ ${SKIP_COMPLEXITY:-0} == 1 ]]; then
    $PY paper/compute.py supp_tab_hyperparameters_neural supp_tab_hyperparameters_tabular \
        supp_tab_compute_time
else
    $PY paper/compute.py
fi
$PY paper/accuracy.py
$PY paper/ablation.py
$PY paper/event_detection.py
$PY paper/subpopulations.py
rm -rf paper/output/.tmp
echo "=== done"
