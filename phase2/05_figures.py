"""Summary figures for the report (reads results/*.csv written by scripts 01-03)."""
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from common import FIGURES, RESULTS

BLUE, ORANGE, INK, MUTED = "#257de0", "#f47230", "#1f1f1f", "#6b6b6b"
plt.rcParams.update({"axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
                     "ytick.color": INK, "font.size": 9, "axes.spines.top": False,
                     "axes.spines.right": False})

ORDER = [("RF (scratch)", "Phase 1"), ("GB", "Phase 1"), ("LogReg", "reference"),
         ("NaiveBayes", "reference"), ("kNN", "reference"),
         ("Soft vote (RF,GB,LR)", "Phase 2"), ("Stack (RF,GB,LR)", "Phase 2"),
         ("Stack (all 5)", "Phase 2"), ("Stack (RF,GB,LR) + FS(all bases)", "Phase 2"),
         ("Stack (RF,GB,LR) + FS(LR only)", "Phase 2")]


def model_comparison():
    F = pd.read_csv(RESULTS / "stacking_folds.csv")
    fs = pd.read_csv(RESULTS / "fs_rule.csv")
    fs = fs[fs.model == "LogReg"].assign(model="LogReg + FS")
    F = pd.concat([F, fs])
    order = ORDER[:3] + [("LogReg + FS", "Phase 2")] + ORDER[3:]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, met, label in [(axes[0], "f1", "F1 (threshold 0.5)"), (axes[1], "auc", "ROC-AUC")]:
        for i, (m, grp) in enumerate(order):
            v = F[F.model == m][met].values
            mean, spread = v.mean(), v.std(ddof=1)
            c = ORANGE if grp == "Phase 2" else BLUE
            ax.errorbar(mean, i, xerr=spread, fmt="o", ms=7, color=c, ecolor=c, elinewidth=2,
                        capsize=0)
            ax.text(mean + spread + 0.004, i, f"{mean:.3f}", va="center", fontsize=8, color=INK)
        rf = F[F.model == "RF (scratch)"][met].mean()
        ax.axvline(rf, color=MUTED, lw=1, ls=":")
        ax.set_xlabel(f"{label}, mean ± one fold standard deviation")
        ax.grid(axis="x", color="#e6e6e6", lw=0.8)
        ax.set_axisbelow(True)
    axes[0].set_xlim(0.02, 0.70)
    axes[1].set_xlim(0.48, 0.83)
    axes[0].set_yticks(range(len(order)))
    axes[0].set_yticklabels([m for m, _ in order])
    axes[0].invert_yaxis()
    h = [plt.Line2D([], [], marker="o", ls="", color=BLUE, label="Phase 1 / reference model"),
         plt.Line2D([], [], marker="o", ls="", color=ORANGE, label="Phase 2 extension")]
    fig.legend(handles=h, loc="upper center", ncol=2, fontsize=8, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    fig.savefig(FIGURES / "model_comparison.png", dpi=180)


def fs_frequency():
    f = pd.read_csv(RESULTS / "fs_rule_frequency.csv").head(16)[::-1]
    fig, ax = plt.subplots(figsize=(5, 4))
    ax.barh(f.feature, f.fraction, color=BLUE, height=0.6)
    for y, v in enumerate(f.fraction):
        ax.text(v + 0.01, y, f"{v:.0%}", va="center", fontsize=7, color=INK)
    ax.set_xlim(0, 1.12)
    ax.set_xlabel("fraction of the 25 training folds in which the feature was kept")
    ax.set_title("Features kept by the importance > mean rule", fontsize=9, color=INK)
    fig.tight_layout()
    fig.savefig(FIGURES / "fs_frequency.png", dpi=180)


if __name__ == "__main__":
    model_comparison()
    fs_frequency()
