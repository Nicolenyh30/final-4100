## CS4100 Course Project: Student At-Risk Prediction

Target: `at_risk = 1 if G3 < 10 else 0` (UCI Student Performance, math course).
G1/G2/G3 are never used as features.

### Layout
```
student_project/student_project.py   Phase 1: loading, preprocessing, GB pipeline,
                                     DecisionTree + RandomForest from scratch
tests/test_phase_1.py                Phase 1 autograder tests (18/18 pass)
tests/test_phase_2_validation.py      regression checks for fold-local feature selection
phase2/                              Phase 2 extensions (FULL dataset, datasets/student-mat.csv)
  common.py                          data loading, CV protocol, model factories, metrics
  feature_selection.py               feature rankers (MI, RF importance, L1, RFE)
  stacking.py                        hand-written stacking classifier (out-of-fold meta-features)
  online.py                          stream simulation + cost-sensitive (randomized) weighted majority
  01_baselines.py                    Phase 1 models re-evaluated on the full data
  02_feature_selection.py            extension 1: feature selection (1 pt)
  03_stacking.py                     extension 2: stacking (1 pt)
  04_online_learning.py              extension 3: online learning (2 pts)
  run_all.sh                         reproduces every result
  results/  figures/                 outputs used in the report
report/report.tex                    Phase 2 report (compile with pdflatex, e.g. on Overleaf)
```

### Setup
```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

### Phase 1 tests
```bash
pytest tests/test_phase_1.py
```

Run all tests, including the Phase 2 validation regression checks:
```bash
python -m pytest -q
```

### Phase 2 experiments
```bash
cd phase2 && PYTHON=python ./run_all.sh
```
Evaluation: 5-fold stratified CV repeated 5 times (25 paired folds, seed 2026) on all 395
students for offline experiments; online experiments use 20 seeds for each of two arrival
orders. Feature selection is refit inside each inner training fold for both nested tuning
and stacking. Final models refit their selectors on the full outer training fold.
Figure error bars show one fold standard deviation, not a confidence interval.
The full runner also copies regenerated figures into `report/figures/`.

To rerun only nested feature-selection tuning after generating the baseline results:
```bash
cd phase2
../.venv/bin/python -u 02_feature_selection.py B
```
The `A`, `B`, and `D` arguments run the grid, nested tuning, and mean-importance rule,
respectively; without arguments, all three run.
