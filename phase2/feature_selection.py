"""Feature-ranking methods used for dataset dimensionality reduction (extension 1).

Every ranker is fitted on TRAINING rows only (it is called inside each CV fold),
so the held-out fold never influences which features are kept.
"""
import numpy as np
from sklearn.feature_selection import mutual_info_classif
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

from common import ScratchRF


def rank_mi(X, y, seed=0):
    """Filter: mutual information between each feature and the label."""
    return np.argsort(-mutual_info_classif(X, y, random_state=seed))


def rank_rf_importance(X, y, seed=0, n_estimators=30):
    """Embedded: mean impurity decrease in the Phase-1 from-scratch random forest."""
    imp = ScratchRF(n_estimators=n_estimators, random_state=seed).fit(X, y).feature_importances_
    return np.argsort(-imp)


def _l1_logreg(C):
    try:   # scikit-learn <= 1.7
        return LogisticRegression(penalty="l1", solver="liblinear", C=C, class_weight="balanced")
    except TypeError:   # scikit-learn >= 1.8 removed `penalty`
        return LogisticRegression(C=C, l1_ratio=1.0, solver="saga", class_weight="balanced",
                                  max_iter=5000)


def rank_l1(X, y, seed=0, C=0.1):
    """Embedded: |coefficient| of an L1-regularised (lasso) logistic regression."""
    coef = _l1_logreg(C).fit(StandardScaler().fit_transform(X), y).coef_[0]
    return np.argsort(-np.abs(coef))


def rank_rfe(X, y, seed=0, drop_frac=0.2, n_estimators=30):
    """Wrapper: recursive feature elimination with the from-scratch RF.
    Repeatedly refit on the surviving features and drop the least important 20%.
    Returned order = survivors first, then features in reverse order of elimination."""
    remaining = list(range(X.shape[1]))
    eliminated = []
    while len(remaining) > 1:
        imp = ScratchRF(n_estimators=n_estimators, random_state=seed).fit(
            X[:, remaining], y).feature_importances_
        n_drop = max(1, int(drop_frac * len(remaining)))
        drop = [remaining[i] for i in np.argsort(imp)[:n_drop]]
        eliminated += drop
        remaining = [r for r in remaining if r not in drop]
    return np.array(remaining + eliminated[::-1])


RANKERS = {"MI filter": rank_mi, "RF importance": rank_rf_importance,
           "L1 logistic": rank_l1, "RFE (scratch RF)": rank_rfe}


def select_above_mean_importance(X, y, seed=0, n_estimators=30):
    """Tuning-free rule (the default threshold of scikit-learn's SelectFromModel): keep every
    feature whose from-scratch-RF importance is above the mean importance (= 1 / n_features).
    No k has to be chosen, so nothing is tuned on held-out data."""
    imp = ScratchRF(n_estimators=n_estimators, random_state=seed).fit(X, y).feature_importances_
    return np.where(imp > imp.mean())[0]


def make_selector(ranker, k=None):
    """Callable (X, y, seed) -> selected column indices, for StackingClassifier.
    ranker="RF importance > mean" uses the tuning-free rule (k ignored)."""
    if ranker == "RF importance > mean":
        return select_above_mean_importance
    def select(X, y, seed=0):
        return np.sort(RANKERS[ranker](X, y, seed)[:k])
    return select
