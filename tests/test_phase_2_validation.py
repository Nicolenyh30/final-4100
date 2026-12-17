"""Regression checks for label isolation during nested validation and stacking."""
import importlib.util
from pathlib import Path
import sys

import numpy as np
import pytest
from sklearn.model_selection import StratifiedKFold

PHASE2 = Path(__file__).resolve().parents[1] / "phase2"
sys.path.insert(0, str(PHASE2))

from stacking import StackingClassifier


def load_feature_experiment():
    spec = importlib.util.spec_from_file_location("feature_experiment", PHASE2 / "02_feature_selection.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("selection", ["shared", "per_base", "both"])
def test_stacking_selectors_exclude_each_oof_validation_fold(selection):
    # Column zero identifies rows, so the selector's training population is observable.
    X = np.column_stack([np.arange(30), np.tile([0., 1., 2.], 10),
                         np.tile([1., 0.], 15), np.arange(30) ** 2])
    y = np.tile([0, 1], 15)
    calls = {"shared": [], "per_base": []}

    def selector(kind):
        def select(Xtr, ytr, seed):
            calls[kind].append(frozenset(Xtr[:, 0].astype(int)))
            if kind == "shared":
                assert Xtr.shape[1] == 4
                return np.array([0, 2, 3])
            assert Xtr.shape[1] == (3 if selection == "both" else 4)
            return np.array([0, 2])
        return select

    kwargs = {}
    if selection in ("shared", "both"):
        kwargs["selector"] = selector("shared")
    if selection in ("per_base", "both"):
        kwargs["base_selectors"] = {"LogReg": selector("per_base")}
    model = StackingClassifier(base_names=("LogReg",), n_inner=3, seed=7, **kwargs).fit(X, y)
    folds = list(StratifiedKFold(3, shuffle=True, random_state=7).split(X, y))
    expected = [frozenset(tr) for tr, _ in folds] + [frozenset(range(len(y)))]
    for kind, observed in calls.items():
        if kind == selection or selection == "both":
            assert observed == expected
            for used, (_, held_out) in zip(observed, folds):
                assert used.isdisjoint(held_out)
        else:
            assert observed == []
    probabilities = model.predict_proba(X)
    assert probabilities.shape == (30, 2)
    np.testing.assert_allclose(probabilities.sum(axis=1), 1)


class RankedColumns(np.ndarray):
    """Keep selection provenance when a ranking is sliced to its top k columns."""
    def __new__(cls, n_features, training_ids):
        result = np.arange(n_features).view(cls)
        result.training_ids = frozenset(training_ids)
        return result

    def __array_finalize__(self, source):
        self.training_ids = getattr(source, "training_ids", None)


def test_nested_feature_selection_never_uses_validation_labels(monkeypatch):
    module = load_feature_experiment()
    X = np.column_stack([np.arange(36), np.tile([0., 1.], 18)])
    y = np.tile([0, 1], 18)
    outer_train, outer_test = np.arange(30), np.arange(30, 36)
    evaluations = []

    def rank(Xtr, ytr, seed):
        return RankedColumns(Xtr.shape[1], Xtr[:, 0].astype(int))

    def evaluate(model, Xtr, ytr, Xte, yte, cols, seed):
        # A correct estimator must fit its selector on exactly the estimator's training rows.
        assert cols.training_ids == frozenset(Xtr[:, 0].astype(int))
        assert cols.training_ids.isdisjoint(Xte[:, 0].astype(int))
        evaluations.append(len(Xtr))
        return {"f1": 0.5, "auc": 0.5}

    monkeypatch.setitem(module.RANKERS, module.NESTED_RANKER, rank)
    monkeypatch.setattr(module, "fit_eval", evaluate)
    monkeypatch.setattr(module, "MODELS", ["LogReg"])
    monkeypatch.setattr(module, "KS", [1])
    results, _ = module.part_b(X, y, [(outer_train, outer_test)], 2, ["row_id", "x"])
    assert len(results) == 1
    assert evaluations.count(20) == 6  # two candidate sizes, three inner folds
    assert evaluations.count(30) == 1  # selected size refit for the outer evaluation


def test_part_b_cli_does_not_rerun_grid_or_rule(monkeypatch, tmp_path):
    module = load_feature_experiment()
    import pandas as pd

    X = pd.DataFrame({"x": np.arange(12)})
    y = np.tile([0, 1], 6)
    baseline = pd.DataFrame({"model": ["LogReg"], "fold": [0], "f1": [0.5], "auc": [0.5]})
    baseline.to_csv(tmp_path / "baseline_folds.csv", index=False)
    monkeypatch.setattr(module, "RESULTS", tmp_path)
    monkeypatch.setattr(module, "MODELS", ["LogReg"])
    monkeypatch.setattr(module, "load_full", lambda: (X, y, None))
    monkeypatch.setattr(module, "cv_splits", lambda *args: [])
    monkeypatch.setattr(module.sys, "argv", ["02_feature_selection.py", "B"])

    def unexpected(*args):
        pytest.fail("Requesting B must not run part A or D")

    monkeypatch.setattr(module, "part_a", unexpected)
    monkeypatch.setattr(module, "part_d", unexpected)
    monkeypatch.setattr(module, "part_b", lambda *args: (
        baseline.assign(k_chosen=1), pd.DataFrame({"feature": ["x"], "fraction": [1.0]})))
    module.main()
    assert (tmp_path / "fs_nested.csv").is_file()
    assert not (tmp_path / "fs_grid.csv").exists()
