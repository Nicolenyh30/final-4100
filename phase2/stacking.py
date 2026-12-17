"""Stacked generalisation (AIMA 19.8.3) implemented by hand.

Level-0: base learners (incl. the from-scratch RF and GB from Phase 1).
Level-1: logistic regression trained on OUT-OF-FOLD base-learner probabilities,
so the meta-learner never sees a probability produced by a model that was trained
on the same row (that would leak and make it over-trust overfit learners like RF).
"""
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold

from common import MODEL_FACTORIES, proba1


def _logit(p, eps=1e-4):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


class StackingClassifier:
    def __init__(self, base_names=("RF (scratch)", "GB", "LogReg"), n_inner=5, seed=0,
                 selector=None, meta_C=1.0, base_selectors=None):
        """
        base_names: keys of MODEL_FACTORIES
        selector:   optional callable (X, y, seed) -> column indices; if given, feature
                    selection is refit inside each inner training fold, then refit on
                    all training rows for the final base models
        base_selectors: optional {base_name: selector} applying feature selection only to
                    some base models (e.g. only to the linear model); learned on the rows
                    that base model is trained on, i.e. also inside every inner fold
        """
        self.base_selectors = dict(base_selectors or {})
        self.base_names = list(base_names)
        self.n_inner = n_inner
        self.seed = seed
        self.selector = selector
        self.meta_C = meta_C

    def _cols(self, X):
        return X if self.cols_ is None else X[:, self.cols_]

    def _fit_base(self, name, X, y):
        """Fit one base model (with its own feature selector, if any); return (model, cols)."""
        sel = self.base_selectors.get(name)
        cols = None if sel is None else sel(X, y, self.seed)
        Xb = X if cols is None else X[:, cols]
        return MODEL_FACTORIES[name](seed=self.seed).fit(Xb, y), cols

    @staticmethod
    def _proba(model_cols, X):
        m, cols = model_cols
        return proba1(m, X if cols is None else X[:, cols])

    def fit(self, X, y):
        X, y = np.asarray(X, dtype=float), np.asarray(y)
        # 1) out-of-fold level-0 predictions -> meta training set
        Z = np.zeros((len(y), len(self.base_names)))
        inner = StratifiedKFold(self.n_inner, shuffle=True, random_state=self.seed)
        for itr, iva in inner.split(X, y):
            # Both shared and per-model selectors must exclude the held-out labels.
            cols = None if self.selector is None else self.selector(X[itr], y[itr], self.seed)
            Xtr = X[itr] if cols is None else X[itr][:, cols]
            Xva = X[iva] if cols is None else X[iva][:, cols]
            for j, name in enumerate(self.base_names):
                Z[iva, j] = self._proba(self._fit_base(name, Xtr, y[itr]), Xva)
        self.Z_oof_ = Z
        # 2) meta learner on logits of the OOF probabilities
        self.meta_ = LogisticRegression(C=self.meta_C, class_weight="balanced", max_iter=2000).fit(_logit(Z), y)
        # 3) refit every base learner on all training data
        self.cols_ = None if self.selector is None else self.selector(X, y, self.seed)
        Xs = self._cols(X)
        self.bases_ = [self._fit_base(n, Xs, y) for n in self.base_names]
        return self

    def base_proba(self, X):
        Xs = self._cols(np.asarray(X, dtype=float))
        return np.column_stack([self._proba(mc, Xs) for mc in self.bases_])

    def predict_proba(self, X):
        p = self.meta_.predict_proba(_logit(self.base_proba(X)))[:, 1]
        return np.column_stack([1 - p, p])

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)

    @property
    def meta_weights(self):
        return dict(zip(self.base_names, self.meta_.coef_[0]))
