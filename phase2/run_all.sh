#!/usr/bin/env bash
# Reproduce every Phase 2 number and figure (full dataset). Total runtime ~1 hour on a laptop.
set -euo pipefail
cd "$(dirname "$0")"
PY=${PYTHON:-python}
mkdir -p results figures ../report/figures
"$PY" -u 01_baselines.py        | tee results/baselines_log.txt
"$PY" -u 02_feature_selection.py | tee results/fs_log.txt
"$PY" -u 03_stacking.py         | tee results/stacking_log.txt
"$PY" -u 04_online_learning.py  | tee results/online_log.txt
"$PY" -u 05_figures.py
cp figures/*.png ../report/figures/
