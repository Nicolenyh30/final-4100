"""Extension 2 (1 pt): stacking (AIMA 19.8.3) on top of the Phase-1 models.

Same 25 outer CV folds and seeds as 01_baselines.py, so results are paired fold-by-fold.
Variants
  Soft vote (RF,GB,LR)      : plain average of probabilities (no learned combination)
  Stack (RF,GB,LR)          : required configuration (Phase-1 RF + GB + one other model)
  Stack (all 5)             : + Naive Bayes + kNN
  Stack (RF,GB,LR) + FS(all bases): every base model uses the features kept by extension 1
  Stack (RF,GB,LR) + FS(LR only)  : only the linear model uses them; trees keep all features
                                    (trees already perform embedded feature selection)
Outputs: results/stacking.csv, results/stacking_folds.csv, results/stacking_tests.csv,
         results/stacking_meta_weights.csv
"""
import sys

import numpy as np
import pandas as pd

from common import RESULTS, Timer, cv_splits, load_full, metrics, paired_test, summarize
from feature_selection import make_selector
from stacking import StackingClassifier

FS_RULE = "RF importance > mean"     # tuning-free rule from 02_feature_selection.py (part D)

VARIANTS = {
    "Stack (RF,GB,LR)": dict(base_names=("RF (scratch)", "GB", "LogReg")),
    "Stack (all 5)": dict(base_names=("RF (scratch)", "GB", "LogReg", "NaiveBayes", "kNN")),
    "Stack (RF,GB,LR) + FS(all bases)": dict(
        base_names=("RF (scratch)", "GB", "LogReg"), selector=make_selector(FS_RULE)),
    "Stack (RF,GB,LR) + FS(LR only)": dict(
        base_names=("RF (scratch)", "GB", "LogReg"),
        base_selectors={"LogReg": make_selector(FS_RULE)}),
}


def main():
    X, y, _ = load_full()
    Xv = X.values
    splits = cv_splits(Xv, y)
    base = pd.read_csv(RESULTS / "baseline_folds.csv")
    fold_rows, rows, weights = [], [], []

    for name, kw in VARIANTS.items():
        per = []
        with Timer() as t:
            for k, (tr, te) in enumerate(splits):
                st = StackingClassifier(seed=k, **kw).fit(Xv[tr], y[tr])
                p = st.predict_proba(Xv[te])[:, 1]
                r = metrics(y[te], p)
                per.append(r)
                fold_rows.append({"model": name, "fold": k, **r})
                weights.append({"model": name, "fold": k, **st.meta_weights})
                if name == "Stack (RF,GB,LR)":       # soft-vote ablation uses the same bases
                    pv = st.base_proba(Xv[te]).mean(axis=1)
                    fold_rows.append({"model": "Soft vote (RF,GB,LR)", "fold": k,
                                      **metrics(y[te], pv)})
        rows.append(summarize(per, name))
        print(f"{name:45s} F1 {rows[-1]['f1_mean']:.3f}±{rows[-1]['f1_std']:.3f}  "
              f"AUC {rows[-1]['auc_mean']:.3f}±{rows[-1]['auc_std']:.3f}  ({t.dt:.0f}s)",
              flush=True)

    F = pd.concat([base, pd.DataFrame(fold_rows)], ignore_index=True)
    F.to_csv(RESULTS / "stacking_folds.csv", index=False)
    summary = F.groupby("model")[["f1", "auc"]].agg(["mean", "std"])
    summary.to_csv(RESULTS / "stacking.csv")
    print(summary.round(3))

    tests = []
    piv = {m: F[F.model == m].sort_values("fold") for m in F.model.unique()}
    for stack in [n for n in piv if n.startswith("Stack")]:
        for ref in ["RF (scratch)", "GB", "LogReg", "Soft vote (RF,GB,LR)", "Stack (RF,GB,LR)"]:
            if ref == stack:
                continue
            for met in ["f1", "auc"]:
                r = paired_test(piv[ref][met].values, piv[stack][met].values)
                tests.append({"model": stack, "vs": ref, "metric": met, **r})
    T = pd.DataFrame(tests)
    T.to_csv(RESULTS / "stacking_tests.csv", index=False)
    print(T.round(4).to_string())
    W = pd.DataFrame(weights)
    W.groupby("model").agg(["mean", "std"]).to_csv(RESULTS / "stacking_meta_weights.csv")
    print(W.groupby("model").mean(numeric_only=True).drop(columns="fold").round(3))


if __name__ == "__main__":
    main()
