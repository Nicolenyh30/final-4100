# student_project/student_project.py
"""
CS4100 Phase 1: student at-risk prediction.

Contents
- Section A: data loading + EDA helpers
- Section B: preprocessing + sklearn Gradient Boosting pipeline
- Section C: Decision Tree / Random Forest implemented from scratch (numpy only)

Target: at_risk = 1 if G3 < 10 else 0. G1/G2/G3 are never used as features.
"""

from pathlib import Path
from collections import Counter

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
GRADE_COLS = ["G1", "G2", "G3"]
TARGET = "at_risk"


# -------------------------
# Section A: Data Loading
# -------------------------
def _read_csv_any_sep(path):
    """Read a CSV whose separator is either ';' (UCI original) or ','."""
    with open(path, "r", encoding="utf-8") as fh:
        header = fh.readline()
    sep = ";" if header.count(";") > header.count(",") else ","
    return pd.read_csv(path, sep=sep)


def load_data(path=None):
    """
    Load the student dataset and return a pandas DataFrame.

    If path is None, the first existing file in this order is used:
    student-mat-mini.csv (repo root), datasets/student-mat-mini.csv,
    datasets/student-mat.csv, student-mat.csv.
    Pass path="full" as a shortcut for datasets/student-mat.csv.
    """
    if path == "full":
        path = ROOT / "datasets" / "student-mat.csv"
    if path is None:
        candidates = [
            ROOT / "student-mat-mini.csv",
            ROOT / "datasets" / "student-mat-mini.csv",
            ROOT / "datasets" / "student-mat.csv",
            ROOT / "student-mat.csv",
        ]
        path = next((p for p in candidates if p.exists()), None)
        if path is None:
            raise FileNotFoundError("No student-mat CSV found in repo root or datasets/.")
    df = _read_csv_any_sep(path)
    # grades are sometimes quoted strings in the UCI file; make sure they are numeric
    for c in GRADE_COLS:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats(df=None):
    """Return {"mean_G3": ..., "median_absences": ...} (plus a few extras)."""
    if df is None:
        df = load_data()
    return {
        "mean_G3": float(df["G3"].mean()),
        "median_absences": float(df["absences"].median()),
        "n_rows": int(len(df)),
        "at_risk_rate": float((df["G3"] < 10).mean()),
    }


def compute_correlations(df=None):
    """Pearson correlations between numeric columns."""
    if df is None:
        df = load_data()
    return df.corr(numeric_only=True)


def encode_features(df):
    """
    Turn the raw student table into a numeric feature matrix WITHOUT any
    statistics that depend on other rows (so it is safe to call before a split).
    - drops grades and any pre-existing target column (leakage)
    - one-hot encodes categorical columns (drop_first for binary yes/no style cols)
    Returns a float DataFrame (unscaled).
    """
    X = df.drop(columns=[c for c in GRADE_COLS + [TARGET] if c in df.columns]).copy()
    cat_cols = X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    num_cols = [c for c in X.columns if c not in cat_cols]
    for c in num_cols:
        X[c] = pd.to_numeric(X[c], errors="coerce")
    if cat_cols:
        for c in cat_cols:
            X[c] = X[c].astype(str)
        dummies = pd.get_dummies(X[cat_cols], drop_first=False, dtype=float)
        # for binary columns keep a single indicator (the second column is redundant)
        keep = []
        for c in cat_cols:
            cols = [d for d in dummies.columns if d.startswith(c + "_")]
            keep.extend(cols[1:] if len(cols) == 2 else cols)
        X = pd.concat([X[num_cols].astype(float), dummies[keep]], axis=1)
    return X.astype(float)


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    - at_risk = (G3 < 10).astype(int), created from the raw grades before anything else
    - G1, G2, G3 removed from the features (leakage)
    - categoricals one-hot encoded -> no object dtypes remain
    - missing values imputed (median for numeric, indicator columns get 0)
    - every feature min-max scaled to [0, 1] (constant columns become 0)
    """
    df = df.copy()
    y = (pd.to_numeric(df["G3"], errors="coerce") < 10).astype(int)

    X = encode_features(df)
    X = X.fillna(X.median(numeric_only=True)).fillna(0.0)

    mn, mx = X.min(), X.max()
    rng = (mx - mn).replace(0, 1.0)
    X = ((X - mn) / rng).clip(0.0, 1.0)

    X[TARGET] = y.values
    return X


# -------------------------
# Section B: Gradient Boosting Pipeline
# -------------------------
def _numeric_columns(X):
    """Column selector: numeric columns of a DataFrame, or every column of an ndarray."""
    if isinstance(X, pd.DataFrame):
        return X.select_dtypes(include=np.number).columns.tolist()
    return list(range(np.asarray(X).shape[1]))


def _categorical_columns(X):
    if isinstance(X, pd.DataFrame):
        return X.select_dtypes(include=["object", "string", "category", "bool"]).columns.tolist()
    return []


def build_preprocessor():
    """ColumnTransformer that handles raw (mixed dtype), numeric DataFrame or ndarray input."""
    from sklearn.compose import ColumnTransformer
    from sklearn.impute import SimpleImputer
    from sklearn.pipeline import Pipeline
    from sklearn.preprocessing import MinMaxScaler, OneHotEncoder

    numeric = Pipeline([
        ("impute", SimpleImputer(strategy="median")),
        ("scale", MinMaxScaler()),
    ])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore")),
    ])
    return ColumnTransformer([
        ("num", numeric, _numeric_columns),
        ("cat", categorical, _categorical_columns),
    ])


def make_gb_pipeline(random_state=42, **gb_params):
    """Unfitted preprocessor + GradientBoostingClassifier pipeline."""
    from sklearn.pipeline import Pipeline
    from sklearn.ensemble import GradientBoostingClassifier

    params = dict(n_estimators=150, learning_rate=0.05, max_depth=3,
                  subsample=0.8, random_state=random_state)
    params.update(gb_params)
    return Pipeline([
        ("preprocessor", build_preprocessor()),
        ("classifier", GradientBoostingClassifier(**params)),
    ])


def train_gb_pipeline(X_train=None, y_train=None, **gb_params):
    """
    Build and fit Pipeline([("preprocessor", ColumnTransformer), ("classifier", GB)]).
    If no data is given, the default dataset is loaded and preprocessed.
    """
    if X_train is None or y_train is None:
        proc = preprocess_data(load_data())
        X_train, y_train = proc.drop(columns=[TARGET]), proc[TARGET]
    if not isinstance(X_train, pd.DataFrame):
        X_train = pd.DataFrame(np.asarray(X_train))
    model = make_gb_pipeline(**gb_params)
    model.fit(X_train, np.asarray(y_train).ravel())
    return model


# -------------------------
# Section C: Random Forest (From Scratch)
# -------------------------
def _gini_from_counts(counts):
    """Gini impurity for an array of class-count rows (shape [..., n_classes])."""
    total = counts.sum(axis=-1, keepdims=True)
    total = np.where(total == 0, 1, total)
    p = counts / total
    return 1.0 - (p ** 2).sum(axis=-1)


class DecisionTree:
    """
    CART classification tree (Gini impurity, binary threshold splits).

    The tree is stored as nested dicts:
      leaf:     {"leaf": True,  "proba": np.array([p0, p1, ...])}
      internal: {"leaf": False, "feature": j, "threshold": t, "left": ..., "right": ...}
    Samples with x[j] <= t go left.
    """

    def __init__(self, max_depth=None, min_samples_split=2, min_samples_leaf=1,
                 max_features=None, random_state=None, class_weight=None):
        self.max_depth = max_depth
        self.class_weight = class_weight  # None | "balanced"
        self.min_samples_split = min_samples_split
        self.min_samples_leaf = min_samples_leaf
        self.max_features = max_features  # None | int | float | "sqrt" | "log2"
        self.random_state = random_state
        self.tree = None
        self.classes_ = None
        self.n_features_ = None
        self.feature_importances_ = None

    # ---- helpers ----
    def _n_candidate_features(self):
        d = self.n_features_
        mf = self.max_features
        if mf is None:
            return d
        if mf == "sqrt":
            return max(1, int(np.sqrt(d)))
        if mf == "log2":
            return max(1, int(np.log2(d)))
        if isinstance(mf, float):
            return max(1, int(mf * d))
        return max(1, min(d, int(mf)))

    def _best_split(self, X, y_idx):
        """Search all thresholds of a random subset of features; return best (gain, j, t)."""
        n = len(y_idx)
        k = len(self.classes_)
        onehot = np.eye(k)[y_idx] * self._cw[None, :]   # [n, k] class-weighted counts
        parent = _gini_from_counts(onehot.sum(axis=0))
        best = (0.0, None, None)
        if n < 2:
            return best
        feats = self._rng.choice(self.n_features_, self._n_candidate_features(), replace=False)
        msl = self.min_samples_leaf
        for j in feats:
            order = np.argsort(X[:, j], kind="mergesort")
            xs = X[order, j]
            cum = np.cumsum(onehot[order], axis=0)
            left_counts = cum[:-1]                      # split between position i and i+1
            right_counts = cum[-1] - left_counts
            n_left = np.arange(1, n)
            valid = (xs[:-1] < xs[1:]) & (n_left >= msl) & (n - n_left >= msl)
            if not valid.any():
                continue
            w_left, w_right = left_counts.sum(axis=1), right_counts.sum(axis=1)
            w_impurity = (w_left * _gini_from_counts(left_counts)
                          + w_right * _gini_from_counts(right_counts)) / (w_left + w_right)
            gain = parent - w_impurity
            gain[~valid] = -np.inf
            i = int(np.argmax(gain))
            if gain[i] > best[0] + 1e-12:
                best = (float(gain[i]), int(j), float((xs[i] + xs[i + 1]) / 2.0))
        return best

    def _leaf(self, y_idx):
        counts = np.bincount(y_idx, minlength=len(self.classes_)).astype(float) * self._cw
        return {"leaf": True, "proba": counts / counts.sum()}

    def _build(self, X, y_idx, depth):
        n = len(y_idx)
        if (len(np.unique(y_idx)) == 1
                or (self.max_depth is not None and depth >= self.max_depth)
                or n < self.min_samples_split):
            return self._leaf(y_idx)
        gain, j, t = self._best_split(X, y_idx)
        if j is None:
            return self._leaf(y_idx)
        self.feature_importances_[j] += gain * n
        mask = X[:, j] <= t
        return {
            "leaf": False, "feature": j, "threshold": t,
            "left": self._build(X[mask], y_idx[mask], depth + 1),
            "right": self._build(X[~mask], y_idx[~mask], depth + 1),
        }

    # ---- public API ----
    def fit(self, X, y, class_weights=None):
        """class_weights: optional explicit per-class weights (overrides class_weight)."""
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_, y_idx = np.unique(y, return_inverse=True)
        if class_weights is not None:
            self._cw = np.asarray(class_weights, dtype=float)
        elif self.class_weight == "balanced":
            cnt = np.bincount(y_idx, minlength=len(self.classes_)).astype(float)
            self._cw = len(y_idx) / (len(self.classes_) * np.maximum(cnt, 1))
        else:
            self._cw = np.ones(len(self.classes_))
        self.n_features_ = X.shape[1]
        self.feature_importances_ = np.zeros(self.n_features_)
        self._rng = np.random.default_rng(self.random_state)
        self.tree = self._build(X, y_idx, 0)
        tot = self.feature_importances_.sum()
        if tot > 0:
            self.feature_importances_ /= tot
        return self

    def _leaf_for(self, x):
        node = self.tree
        while not node["leaf"]:
            node = node["left"] if x[node["feature"]] <= node["threshold"] else node["right"]
        return node

    def predict_proba(self, X):
        X = np.asarray(X, dtype=float)
        return np.vstack([self._leaf_for(x)["proba"] for x in X])

    def predict(self, X):
        return self.classes_[np.argmax(self.predict_proba(X), axis=1)]


class RandomForest:
    """
    Bagged ensemble of from-scratch DecisionTrees.
    - each tree is trained on a bootstrap sample (with replacement) of size sample_size
    - each split considers max_features candidate features. Default None (all features)
      gives plain bagging; "sqrt" or "log2" enables random feature subsampling.
      The default min_samples_leaf=3 limits small leaves.
    - predict() = majority vote of the trees; predict_proba() = fraction of votes
    - class_weight="balanced" reweights classes by n / (k * n_c) (computed on the full
      training set) so that leaves are not dominated by the majority (not-at-risk) class
    """

    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42,
                 max_features=None, min_samples_leaf=3, threshold=0.5,
                 class_weight="balanced"):
        self.class_weight = class_weight
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.max_features = max_features
        self.min_samples_leaf = min_samples_leaf
        self.threshold = threshold
        self.trees = []
        self.classes_ = None
        self.feature_importances_ = None

    def fit(self, X, y):
        X = np.asarray(X, dtype=float)
        y = np.asarray(y).ravel()
        self.classes_ = np.unique(y)
        n = len(X)
        m = n if self.sample_size is None else int(min(max(1, self.sample_size), n * 10))
        rng = np.random.default_rng(self.random_state)
        cw = None
        if self.class_weight == "balanced":
            cnt = np.array([(y == c).sum() for c in self.classes_], dtype=float)
            cw = n / (len(self.classes_) * np.maximum(cnt, 1))
        self.trees = []
        for _ in range(self.n_estimators):
            idx = rng.integers(0, n, size=m)            # bootstrap: sample WITH replacement
            tree = DecisionTree(max_depth=self.max_depth, max_features=self.max_features,
                                min_samples_leaf=self.min_samples_leaf,
                                random_state=int(rng.integers(0, 2**31 - 1)))
            yb = y[idx]
            if len(np.unique(yb)) < len(self.classes_):   # degenerate bootstrap: resample
                idx = rng.integers(0, n, size=m)
                yb = y[idx]
            tree.fit(X[idx], yb, class_weights=None if cw is None else
                     cw[np.isin(self.classes_, np.unique(yb))])
            self.trees.append(tree)
        imps = np.zeros(X.shape[1])
        for t in self.trees:
            imps += t.feature_importances_
        self.feature_importances_ = imps / max(1, len(self.trees))
        return self

    def _votes(self, X):
        """[n_samples, n_classes] fraction of trees voting for each class."""
        X = np.asarray(X, dtype=float)
        votes = np.zeros((len(X), len(self.classes_)))
        cls_pos = {c: i for i, c in enumerate(self.classes_)}
        for t in self.trees:
            pred = t.predict(X)
            for i, c in enumerate(pred):
                votes[i, cls_pos[c]] += 1
        return votes / max(1, len(self.trees))

    def predict_proba(self, X):
        return self._votes(X)

    def predict(self, X):
        votes = self._votes(X)
        if len(self.classes_) == 2 and self.threshold != 0.5:
            return self.classes_[(votes[:, 1] >= self.threshold).astype(int)]
        # majority vote (ties broken toward the lower class index)
        return self.classes_[np.argmax(votes, axis=1)]
