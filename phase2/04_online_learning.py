"""Extension 3 (2 pts): online learning from expert advice (AIMA 19.8.6).

Scenario: a school must flag at-risk students as they enrol, before final grades exist.
It starts with a labelled base cohort of N_BASE students; the remaining students arrive in
batches of BATCH ("terms"/"weeks"). Labels of arrived students are revealed afterwards.

Compared, over N_SEEDS random arrival orders (+ a school-shift ordering):
  * every expert, STATIC (trained on base cohort only) vs REFRESHED (retrained each batch)
  * "Select-on-base": pick the expert with lowest CV cost on the base cohort, then follow it
  * Uniform vote (beta = 1, i.e. no learning of weights)
  * Weighted Majority (WM) and Randomized WM over the refreshed experts
Outputs: results/online_*.csv, figures/online_*.png
"""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import f1_score
from sklearn.model_selection import StratifiedKFold

from common import FIGURES, RESULTS, load_full, paired_test, proba1
from online import cost, expert_stream, hedge_bound, make_experts, weighted_majority

N_BASE, BATCH, N_SEEDS, BETA = 60, 25, 20, 0.5
EXPERTS = ["RF (scratch)", "GB", "LogReg", "NaiveBayes", "kNN", "Always at-risk", "Never at-risk"]
BETAS = [0.1, 0.3, 0.5, 0.7, 0.9, 1.0]


def select_on_base(X, y, seed):
    """Index of the expert with the lowest 5-fold CV cost on the base cohort."""
    facts = make_experts(EXPERTS, seed)
    costs = np.zeros(len(EXPERTS))
    for tr, va in StratifiedKFold(5, shuffle=True, random_state=seed).split(X, y):
        for j, n in enumerate(EXPERTS):
            m = facts[n]().fit(X[tr], y[tr])
            costs[j] += cost((proba1(m, X[va]) >= 0.5).astype(int), y[va]).sum()
    return int(np.argmin(costs))


def orders(y, df, scenario, seed):
    rng = np.random.default_rng(seed)
    if scenario == "random":
        return rng.permutation(len(y))
    # school shift: all GP students (random order) arrive first, MS students arrive last
    gp = np.where(df["school"].values == "GP")[0]
    ms = np.where(df["school"].values == "MS")[0]
    return np.concatenate([rng.permutation(gp), rng.permutation(ms)])


def run(scenario, X, y, df):
    rows, curves = [], []
    for s in range(N_SEEDS):
        order = orders(y, df, scenario, s)
        names, E_static, yt = expert_stream(X, y, order, N_BASE, BATCH, EXPERTS, refresh=False, seed=s)
        _, E_ref, _ = expert_stream(X, y, order, N_BASE, BATCH, EXPERTS, refresh=True, seed=s)
        sel = select_on_base(X[order[:N_BASE]], y[order[:N_BASE]], s)
        row = {"scenario": scenario, "seed": s}
        for j, n in enumerate(names):
            row[f"cost|{n}|static"] = cost(E_static[:, j], yt).sum()
            row[f"cost|{n}|refresh"] = cost(E_ref[:, j], yt).sum()
            row[f"f1|{n}|refresh"] = f1_score(yt, E_ref[:, j], zero_division=0)
        row["cost|Select-on-base|refresh"] = cost(E_ref[:, sel], yt).sum()
        row["f1|Select-on-base|refresh"] = f1_score(yt, E_ref[:, sel], zero_division=0)
        row["selected"] = names[sel]
        best = min(row[f"cost|{n}|refresh"] for n in names)
        row["cost|Best expert (hindsight)|refresh"] = best
        for b in BETAS:
            r = weighted_majority(E_ref, yt, beta=b, seed=s)
            row[f"cost|WM b={b}|refresh"] = cost(r["wm"], yt).sum()
            row[f"cost|RWM b={b}|refresh"] = r["rwm_expected_loss"].sum()
            row[f"f1|WM b={b}|refresh"] = f1_score(yt, r["wm"], zero_division=0)
            if b == BETA:
                row["hedge_bound"] = hedge_bound(best, len(names), b)
                rs = weighted_majority(E_static, yt, beta=b, seed=s)
                row[f"cost|WM b={b}|static"] = cost(rs["wm"], yt).sum()
                if s == 0:
                    curves.append({"names": names, "E": E_ref, "y": yt, "r": r, "sel": sel})
        rows.append(row)
        print(f"[{scenario}] seed {s}: WM {row[f'cost|WM b={BETA}|refresh']:.1f}  "
              f"best {best:.1f}  select-on-base {row['cost|Select-on-base|refresh']:.1f} "
              f"({names[sel]})")
    return pd.DataFrame(rows), curves


def plot_curves(c, scenario):
    names, E, yt, r = c["names"], c["E"], c["y"], c["r"]
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    t = np.arange(1, len(yt) + 1)
    for j, n in enumerate(names):
        ax[0].plot(t, np.cumsum(cost(E[:, j], yt)), lw=1, alpha=0.7, label=n)
    ax[0].plot(t, np.cumsum(cost(r["wm"], yt)), "k", lw=2.5, label=f"WM (β={BETA})")
    ax[0].set_xlabel("students arrived"); ax[0].set_ylabel("cumulative cost")
    ax[0].set_title(f"Cumulative cost ({scenario} order, seed 0)")
    ax[0].legend(fontsize=7)
    for j, n in enumerate(names):
        ax[1].plot(np.arange(len(r["weights"])), r["weights"][:, j], label=n)
    ax[1].set_xlabel("students arrived"); ax[1].set_ylabel("normalised weight")
    ax[1].set_title("WM expert weights")
    ax[1].set_yscale("log"); ax[1].set_ylim(1e-6, 1.1)
    fig.tight_layout()
    fig.savefig(FIGURES / f"online_curves_{scenario}.png", dpi=150)
    plt.close(fig)


def summarise(d, scenario):
    cols = [c for c in d.columns if c.startswith("cost|") or c.startswith("f1|")]
    out = []
    for c in cols:
        metric, learner, mode = c.split("|")
        out.append({"scenario": scenario, "metric": metric, "learner": learner, "mode": mode,
                    "mean": d[c].mean(), "std": d[c].std(ddof=1)})
    return pd.DataFrame(out)


def main():
    X, y, df = load_full()
    X = X.values
    all_sum, tests = [], []
    for scenario in ["random", "school_shift"]:
        d, curves = run(scenario, X, y, df)
        d.to_csv(RESULTS / f"online_runs_{scenario}.csv", index=False)
        all_sum.append(summarise(d, scenario))
        plot_curves(curves[0], scenario)
        wm = d[f"cost|WM b={BETA}|refresh"]
        # lower cost is better -> paired_test(b, a) reports mean(a - b) as improvement of WM
        for other in ["Select-on-base|refresh", "WM b=1.0|refresh", f"WM b={BETA}|static",
                      "RF (scratch)|refresh", "GB|refresh", "LogReg|refresh"]:
            r = paired_test(wm, d[f"cost|{other}"])
            tests.append({"scenario": scenario, "WM vs": other,
                          "mean cost reduction": r["mean_diff"], "seeds WM better": r["wins"],
                          "ties": r["ties"], "n": r["n"], "p_wilcoxon": r["p_wilcoxon"]})
        for n in EXPERTS:
            r = paired_test(d[f"cost|{n}|refresh"], d[f"cost|{n}|static"])
            tests.append({"scenario": scenario, "WM vs": f"[refresh vs static] {n}",
                          "mean cost reduction": r["mean_diff"], "seeds WM better": r["wins"],
                          "ties": r["ties"], "n": r["n"], "p_wilcoxon": r["p_wilcoxon"]})
        print(f"[{scenario}] hedge bound mean {d['hedge_bound'].mean():.1f} vs "
              f"RWM expected cost {d[f'cost|RWM b={BETA}|refresh'].mean():.1f}")
        print(d["selected"].value_counts().to_dict())
    S = pd.concat(all_sum)
    S.to_csv(RESULTS / "online_summary.csv", index=False)
    T = pd.DataFrame(tests)
    T.to_csv(RESULTS / "online_tests.csv", index=False)
    pd.set_option("display.width", 200)
    print(S[S.metric == "cost"].pivot_table(index="learner", columns=["scenario", "mode"],
                                             values="mean").round(1))
    print(T.round(4).to_string())
    # beta sweep figure
    fig, ax = plt.subplots(figsize=(5, 3.5))
    for scenario in ["random", "school_shift"]:
        s = S[(S.scenario == scenario) & (S.metric == "cost") & (S["mode"] == "refresh")]
        m = [s[s.learner == f"WM b={b}"]["mean"].item() for b in BETAS]
        ax.plot(BETAS, m, "o-", label=f"WM, {scenario}")
        best = s[s.learner == "Best expert (hindsight)"]["mean"].item()
        ax.axhline(best, ls="--", lw=1, color=ax.lines[-1].get_color())
    ax.set_xlabel("β"); ax.set_ylabel("mean total cost on stream")
    ax.set_title("WM vs β (dashed: best expert in hindsight)")
    ax.legend(fontsize=8)
    fig.tight_layout(); fig.savefig(FIGURES / "online_beta.png", dpi=150)


if __name__ == "__main__":
    main()
