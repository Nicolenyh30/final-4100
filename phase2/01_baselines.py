"""Phase-1 models re-evaluated on the FULL dataset with repeated stratified CV.

Output: results/baselines.csv, results/baseline_folds.csv
"""
import numpy as np
import pandas as pd

from common import (MODEL_FACTORIES, RESULTS, Timer, cv_splits, load_full, metrics,
                    proba1, summarize)


def main():
    X, y, _ = load_full()
    Xv = X.values
    splits = cv_splits(Xv, y)
    print(f"Full data: {Xv.shape}, positive rate {y.mean():.3f}, {len(splits)} folds")
    rows, fold_rows = [], []
    for name, factory in MODEL_FACTORIES.items():
        per = []
        with Timer() as t:
            for k, (tr, te) in enumerate(splits):
                m = factory(seed=k).fit(Xv[tr], y[tr])
                r = metrics(y[te], proba1(m, Xv[te]))
                per.append(r)
                fold_rows.append({"model": name, "fold": k, **r})
        rows.append(summarize(per, name))
        print(f"{name:14s} F1 {rows[-1]['f1_mean']:.3f}±{rows[-1]['f1_std']:.3f}  "
              f"AUC {rows[-1]['auc_mean']:.3f}±{rows[-1]['auc_std']:.3f}  ({t.dt:.1f}s)")
    # dummy (majority) baseline for reference
    per = [{"f1": 0.0, "auc": 0.5} for _ in splits]
    rows.append(summarize(per, "Dummy (majority)"))
    pd.DataFrame(rows).to_csv(RESULTS / "baselines.csv", index=False)
    pd.DataFrame(fold_rows).to_csv(RESULTS / "baseline_folds.csv", index=False)


if __name__ == "__main__":
    main()
