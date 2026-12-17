"""Shared utilities for Phase 2 experiments (always on the FULL dataset)."""
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import f1_score, roc_auc_score
from sklearn.model_selection import RepeatedStratifiedKFold

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from student_project.student_project import (  # noqa: E402
    RandomForest, encode_features, load_data, make_gb_pipeline,
)

warnings.filterwarnings("ignore", category=FutureWarning)

RESULTS = ROOT / "phase2" / "results"
FIGURES = ROOT / "phase2" / "figures"
RESULTS.mkdir(exist_ok=True, parents=True)
FIGURES.mkdir(exist_ok=True, parents=True)

N_SPLITS, N_REPEATS, CV_SEED = 5, 5, 2026


def load_full():
    """Full UCI math dataset -> (X DataFrame unscaled, y ndarray, raw df)."""
    df = load_data("full")
    y = (df["G3"] < 10).astype(int).values
    X = encode_features(df)          # row-wise encoding only: safe before splitting
    return X, y, df


def cv_splits(X, y, n_splits=N_SPLITS, n_repeats=N_REPEATS, seed=CV_SEED):
    return list(RepeatedStratifiedKFold(n_splits=n_splits, n_repeats=n_repeats,
                                        random_state=seed).split(X, y))


# ---------------- model factories (all expose fit / predict_proba) ----------------
class ScratchRF:
    """Phase 1 from-scratch RandomForest with a predict_proba-based interface."""

    def __init__(self, n_estimators=50, max_depth=6, random_state=0, **kw):
        self.kw = dict(n_estimators=n_estimators, max_depth=max_depth,
                       random_state=random_state, **kw)

    def fit(self, X, y):
        self.m = RandomForest(**self.kw).fit(np.asarray(X), np.asarray(y))
        return self

    def predict_proba(self, X):
        return self.m.predict_proba(np.asarray(X))

    def predict(self, X):
        return self.m.predict(np.asarray(X))

    @property
    def feature_importances_(self):
        return self.m.feature_importances_


def make_rf(seed=0):
    return ScratchRF(random_state=seed)


def make_gb(seed=0):
    return make_gb_pipeline(random_state=seed)


def make_lr(seed=0):
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import StandardScaler
    return Pipeline([("scale", StandardScaler()),
                     ("clf", LogisticRegression(C=0.1, class_weight="balanced", max_iter=2000))])


def make_knn(seed=0):
    from sklearn.neighbors import KNeighborsClassifier
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler
    return Pipeline([("scale", MinMaxScaler()),
                     ("clf", KNeighborsClassifier(n_neighbors=15, weights="distance"))])


def make_nb(seed=0):
    from sklearn.naive_bayes import GaussianNB
    return GaussianNB()


MODEL_FACTORIES = {
    "RF (scratch)": make_rf,
    "GB": make_gb,
    "LogReg": make_lr,
    "kNN": make_knn,
    "NaiveBayes": make_nb,
}


def proba1(model, X):
    return np.asarray(model.predict_proba(X))[:, 1]


# ---------------- metrics ----------------
def metrics(y_true, p, threshold=0.5):
    yhat = (p >= threshold).astype(int)
    return {"f1": f1_score(y_true, yhat, zero_division=0),
            "auc": roc_auc_score(y_true, p)}


def summarize(per_fold, name):
    """per_fold: list of dicts -> one row with mean/std."""
    d = pd.DataFrame(per_fold)
    row = {"model": name}
    for c in d.columns:
        row[f"{c}_mean"] = d[c].mean()
        row[f"{c}_std"] = d[c].std(ddof=1)
    return row


def paired_test(a, b):
    """Mean difference b - a over CV folds, # folds b wins, Wilcoxon signed-rank p-value."""
    a, b = np.asarray(a), np.asarray(b)
    diff = b - a
    try:
        p = wilcoxon(b, a).pvalue if np.any(diff != 0) else 1.0
    except ValueError:
        p = 1.0
    return {"mean_diff": diff.mean(), "wins": int((diff > 0).sum()),
            "ties": int((diff == 0).sum()), "n": len(diff), "p_wilcoxon": p}


class Timer:
    def __enter__(self):
        self.t = time.time()
        return self

    def __exit__(self, *a):
        self.dt = time.time() - self.t
