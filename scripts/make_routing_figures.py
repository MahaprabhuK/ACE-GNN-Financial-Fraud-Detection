"""
Figures for paper/ace_routing_ieee.tex, drawn from results/focused/*.csv (light theme for print).

    python scripts/make_routing_figures.py
Writes paper/figures/routing_budget_sweep.png (new file; nothing existing is overwritten).
Palette: dataviz reference categorical slots 1-3 (light), validated all-pairs; aqua is below 3:1 contrast
on white, so the values are also given in Table I of the paper (relief rule) and the legend names each line.
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dashboard.research import data as D  # noqa: E402

COL = {"ACE": "#2a78d6", "Random-Matched": "#eb6834", "Inverse-ACE": "#1baf7a"}
FIX = {"Fixed-1": ("o", "#52514e"), "Fixed-2": ("s", "#52514e"), "Fixed-3": ("D", "#52514e")}
OUT = ROOT / "paper" / "figures" / "routing_budget_sweep.png"


def main():
    df = D.budget_df()
    S = D.budget_summary(df)
    plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
    fig, ax = plt.subplots(figsize=(3.5, 2.6), dpi=300)
    for strat, c in COL.items():
        s = S[S.strategy == strat].sort_values("avg_nodes_mean")
        x, y, sd = s.avg_nodes_mean.values, s.pr_auc_mean.values, s.pr_auc_sd.fillna(0).values
        ax.fill_between(x, y - sd, y + sd, color=c, alpha=0.12, linewidth=0)
        ax.plot(x, y, color=c, linewidth=1.6, marker="o", markersize=3.5, markeredgecolor="white",
                markeredgewidth=0.6, label=strat)
    for f, (mk, c) in FIX.items():
        s = S[S.strategy == f]
        if len(s):
            ax.errorbar(s.avg_nodes_mean, s.pr_auc_mean, yerr=s.pr_auc_sd, fmt=mk, color=c, markersize=4,
                        elinewidth=0.8, capsize=2)
            # label above the upper error cap, clear of the routed lines
            ax.annotate(f, (s.avg_nodes_mean.iloc[0], s.pr_auc_mean.iloc[0] + s.pr_auc_sd.iloc[0]), xytext=(0, 3),
                        textcoords="offset points", fontsize=7, ha="center", va="bottom", color="#52514e")
    ax.set_xlim(left=ax.get_xlim()[0] - 1.0)
    ax.set_xlabel("mean context nodes per test transaction")
    ax.set_ylabel("test PR-AUC")
    ax.grid(axis="y", color="#e6e5e0", linewidth=0.6)
    ax.set_xlim(right=ax.get_xlim()[1] + 0.9)
    ax.legend(frameon=False, fontsize=7, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=3,
              handlelength=1.5, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(OUT)
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} (n={df.seed.nunique()} seeds)")


if __name__ == "__main__":
    main()
