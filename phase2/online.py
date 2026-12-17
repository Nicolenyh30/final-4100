"""Online learning from expert advice (AIMA 19.8.6).

Stream simulation: a school starts with a small "base" cohort of labelled students,
then new students arrive one at a time. For each arriving student the system must
flag at-risk / not-at-risk BEFORE the final grade is known; the label is revealed
later and can be used to update.

Experts = classifiers (Phase-1 RF/GB + others + two trivial rules).
Learners  = weighted majority (deterministic) and randomized weighted majority,
            which re-weight experts multiplicatively by beta after each mistake.
Experts can be STATIC (trained once on the base cohort) or REFRESHED (retrained on
all labels seen so far at the end of every batch of arrivals).
"""
import numpy as np

from common import MODEL_FACTORIES, proba1


class ConstantExpert:
    def __init__(self, label):
        self.label = label

    def fit(self, X, y):
        return self

    def predict_proba(self, X):
        p = np.full(len(X), float(self.label))
        return np.column_stack([1 - p, p])


def make_experts(names, seed):
    experts = {}
    for n in names:
        if n == "Always at-risk":
            experts[n] = lambda s=seed: ConstantExpert(1)
        elif n == "Never at-risk":
            experts[n] = lambda s=seed: ConstantExpert(0)
        else:
            experts[n] = (lambda f=MODEL_FACTORIES[n], s=seed: f(seed=s))
    return experts


def cost(pred, y, c_fn=1.0, c_fp=0.5):
    """Asymmetric loss in [0,1]: missing an at-risk student costs c_fn, a false alarm c_fp."""
    pred, y = np.asarray(pred), np.asarray(y)
    return np.where((pred == 0) & (y == 1), c_fn, 0.0) + np.where((pred == 1) & (y == 0), c_fp, 0.0)


def expert_stream(X, y, order, n_base, batch, expert_names, refresh=True, seed=0):
    """
    Simulate arrivals. Every expert is trained on the base cohort; students then arrive in
    `batch`-sized groups (e.g. one group per week). Each expert predicts (threshold 0.5) for
    each arriving student before the label is known. If refresh=True every expert is retrained
    on all labels revealed so far at the end of each batch; otherwise it stays as trained on
    the base cohort.
    Returns (names, expert predictions [T, K], labels [T]).
    """
    X, y = X[order], y[order]
    factories = make_experts(expert_names, seed)
    names = list(factories)

    def train(upto):
        return [factories[n]().fit(X[:upto], y[:upto]) for n in names]

    models = train(n_base)
    preds = []
    for start in range(n_base, len(y), batch):
        stop = min(start + batch, len(y))
        preds.append(np.column_stack(
            [(proba1(m, X[start:stop]) >= 0.5).astype(int) for m in models]))
        if refresh and stop < len(y):
            models = train(stop)
    return names, np.vstack(preds), y[n_base:]


def weighted_majority(E, y, beta=0.5, c_fn=1.0, c_fp=0.5, seed=0):
    """
    Cost-sensitive (randomized) weighted majority over expert predictions E [T, K].

    Update rule (AIMA 19.8.6, generalised from 0/1 mistakes to losses in [0,1]):
        w_k <- w_k * beta ** loss_k(t)
    WM decision: with q = weight share of experts saying "at-risk", predict at-risk iff the
    expected cost of doing so is not larger: (1 - q) * c_fp <= q * c_fn.
    RWM: follow one expert drawn with probability proportional to its weight.
    beta = 1 gives an un-weighted (uniform) cost-sensitive vote.
    """
    rng = np.random.default_rng(seed)
    T, K = E.shape
    w = np.ones(K) / K
    wm, rwm = np.zeros(T, dtype=int), np.zeros(T, dtype=int)
    rwm_expected = np.zeros(T)               # expected loss of RWM (exact, no sampling noise)
    W = np.zeros((T + 1, K))
    W[0] = w
    for t in range(T):
        e = E[t]
        q = w[e == 1].sum()
        wm[t] = int((1 - q) * c_fp <= q * c_fn)
        rwm[t] = e[rng.choice(K, p=w)]
        loss = cost(e, np.full(K, y[t]), c_fn, c_fp)
        rwm_expected[t] = (w * loss).sum()
        w = w * beta ** loss
        w = w / w.sum()                      # renormalising does not change any decision
        W[t + 1] = w
    return {"wm": wm, "rwm": rwm, "rwm_expected_loss": rwm_expected, "weights": W}


def hedge_bound(L_star, K, beta):
    """Randomized WM / Hedge with losses in [0,1]:
    E[L_alg] <= (L* ln(1/beta) + ln K) / (1 - beta)."""
    return (L_star * np.log(1 / beta) + np.log(K)) / (1 - beta)
