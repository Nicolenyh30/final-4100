"""Extension 1 (1 pt): reduced dimensionality via feature selection, applied on top of the
Phase-1 models (from-scratch RF, GB) and logistic regression.

Part A  ranker x k grid: for each outer CV fold, rank features on the training rows only,
        keep the top k, train, evaluate on the held-out fold.
Part B  honest estimate: k is chosen INSIDE each outer training fold by 3-fold inner CV
        (nested CV), so the reported score does not benefit from picking k on test data.
Part C  how often each feature is selected (stability) for the chosen ranker.
Part D  tuning-free rule: keep features whose RF importance exceeds the mean importance
        (SelectFromModel's default threshold). This is the method used downstream (stacking).
Outputs: results/fs_grid.csv, results/fs_nested.csv, results/fs_tests.csv,
         results/fs_frequency.csv, results/fs_rule.csv, results/fs_rule_tests.csv,
         results/fs_rule_frequency.csv, figures/fs_grid.png
Usage:   python 02_feature_selection.py [A] [B] [D]   (default: all parts)
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import StratifiedKFold

from common import (FIGURES, MODEL_FACTORIES, RESULTS, cv_splits, load_full, metrics,
                    paired_test, proba1)
import sys

from feature_selection import RANKERS, select_above_mean_importance

KS = [5, 8, 12, 16, 20, 30]
MODELS = ["RF (scratch)", "GB", "LogReg"]
NESTED_RANKER = "RF importance"


def fit_eval(model, Xtr, ytr, Xte, yte, cols, seed):
    m = MODEL_FACTORIES[model](seed=seed).fit(Xtr[:, cols], ytr)
    return metrics(yte, proba1(m, Xte[:, cols]))


def part_a(Xv, y, splits, n_feat):
    rows = []
    for rname, rank in RANKERS.items():
        for k, (tr, te) in enumerate(splits):
            order = rank(Xv[tr], y[tr], k)
            for K in KS + [n_feat]:
                for model in MODELS:
                    r = fit_eval(model, Xv[tr], y[tr], Xv[te], y[te], order[:K], k)
                    rows.append({"ranker": rname, "k": K, "model": model, "fold": k, **r})
        print(f"[A] {rname} done", flush=True)
    return pd.DataFrame(rows)


def part_b(Xv, y, splits, n_feat, names):
    """Nested CV: choose k (incl. 'all') per model on inner folds by mean inner F1."""
    rows, freq = [], np.zeros(n_feat)
    for k, (tr, te) in enumerate(splits):
        Xtr, ytr = Xv[tr], y[tr]
        order = RANKERS[NESTED_RANKER](Xtr, ytr, k)
        freq[order[:16]] += 1
        inner = list(StratifiedKFold(3, shuffle=True, random_state=k).split(Xtr, ytr))
        # Cache one ranking per inner TRAINING fold, shared across models and k.
        # The outer-training ranking is only used for the final outer evaluation.
        inner_rankings = [(a, b, RANKERS[NESTED_RANKER](Xtr[a], ytr[a], k))
                          for a, b in inner]
        for model in MODELS:
            score = {}
            for K in KS + [n_feat]:
                score[K] = np.mean([fit_eval(model, Xtr[a], ytr[a], Xtr[b], ytr[b],
                                             inner_order[:K], k)["f1"]
                                    for a, b, inner_order in inner_rankings])
            K_best = max(score, key=score.get)
            r = fit_eval(model, Xtr, ytr, Xv[te], y[te], order[:K_best], k)
            rows.append({"model": model, "fold": k, "k_chosen": K_best, **r})
        print(f"[B] fold {k}: " + ", ".join(f"{r['model']} k={r['k_chosen']}"
                                            for r in rows[-3:]), flush=True)
    f = pd.DataFrame({"feature": names, "times_in_top16": freq, "fraction": freq / len(splits)})
    return pd.DataFrame(rows), f.sort_values("times_in_top16", ascending=False)


def part_d(Xv, y, splits, names, base):
    rows, freq = [], np.zeros(len(names))
    for k, (tr, te) in enumerate(splits):
        cols = select_above_mean_importance(Xv[tr], y[tr], k)
        freq[cols] += 1
        for model in MODELS:
            r = fit_eval(model, Xv[tr], y[tr], Xv[te], y[te], cols, k)
            rows.append({"model": model, "fold": k, "n_features": len(cols), **r})
    D = pd.DataFrame(rows)
    D.to_csv(RESULTS / "fs_rule.csv", index=False)
    pd.DataFrame({"feature": names, "times_selected": freq, "fraction": freq / len(splits)}
                 ).sort_values("times_selected", ascending=False).to_csv(
        RESULTS / "fs_rule_frequency.csv", index=False)
    tests = []
    for model in MODELS:
        b0 = base[base.model == model].sort_values("fold")
        b1 = D[D.model == model].sort_values("fold")
        for met in ["f1", "auc"]:
            r = paired_test(b0[met].values, b1[met].values)
            tests.append({"model": model, "metric": met, "all_features": b0[met].mean(),
                          "selected": b1[met].mean(), "mean_n_features": b1.n_features.mean(),
                          **r})
    T = pd.DataFrame(tests)
    T.to_csv(RESULTS / "fs_rule_tests.csv", index=False)
    print("[D] importance > mean rule")
    print(T.round(4).to_string())
    print(pd.read_csv(RESULTS / "fs_rule_frequency.csv").head(20).to_string())


def main():
    X, y, _ = load_full()
    Xv, n_feat = X.values, X.shape[1]
    splits = cv_splits(Xv, y)
    base = pd.read_csv(RESULTS / "baseline_folds.csv")
    parts = set(sys.argv[1:]) or {"A", "B", "D"}
    if "D" in parts:
        part_d(Xv, y, splits, list(X.columns), base)
    if "A" in parts:
        A = part_a(Xv, y, splits, n_feat)
        A.to_csv(RESULTS / "fs_grid.csv", index=False)
        grid = A.groupby(["ranker", "model", "k"])[["f1", "auc"]].mean().round(3)
        print(grid.unstack("model").to_string())

        fig, axes = plt.subplots(2, 3, figsize=(13, 6.5), sharex=True)
        for j, model in enumerate(MODELS):
            for i, met in enumerate(["f1", "auc"]):
                ax = axes[i, j]
                for rname in RANKERS:
                    g = A[(A.ranker == rname) & (A.model == model)].groupby("k")[met].mean()
                    ax.plot(g.index, g.values, "o-", ms=3, label=rname)
                full = base[base.model == model][met].mean()
                ax.axhline(full, color="k", ls="--", lw=1, label="all 43 features")
                ax.set_title(f"{model}: {met.upper()}")
                if i == 1:
                    ax.set_xlabel("number of features kept (k)")
        axes[0, 0].legend(fontsize=7)
        fig.tight_layout()
        fig.savefig(FIGURES / "fs_grid.png", dpi=150)
        plt.close(fig)

    if "B" not in parts:
        return

    B, freq = part_b(Xv, y, splits, n_feat, list(X.columns))
    B.to_csv(RESULTS / "fs_nested.csv", index=False)
    freq.to_csv(RESULTS / "fs_frequency.csv", index=False)
    tests = []
    for model in MODELS:
        b0 = base[base.model == model].sort_values("fold")
        b1 = B[B.model == model].sort_values("fold")
        for met in ["f1", "auc"]:
            r = paired_test(b0[met].values, b1[met].values)
            tests.append({"model": model, "metric": met, "no_FS": b0[met].mean(),
                          "nested_FS": b1[met].mean(), **r})
        tests[-1]["median_k"] = b1.k_chosen.median()
        tests[-2]["median_k"] = b1.k_chosen.median()
    T = pd.DataFrame(tests)
    T.to_csv(RESULTS / "fs_tests.csv", index=False)
    print(T.round(4).to_string())
    print(B.groupby("model").k_chosen.value_counts().to_string())
    print(freq.head(16).to_string())


if __name__ == "__main__":
    main()
