"""
Figures for the IEEE paper (Word and LaTeX versions).

    python src/paper/make_figures.py

Writes to paper/figures/:
  ace_cascade_architecture.png   method diagram (Section III)
  cost_vs_prauc.png              PR-AUC vs nodes per transaction, confirmation seeds
  perfold_prauc.png              per-fold PR-AUC, confirmation seeds
Inputs: results/v2/cv/confirm_per_seed.csv (from run_v2_confirm_analysis.py)
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch  # noqa: E402

ROOT = Path(__file__).resolve().parents[2]
FIG = ROOT / "paper" / "figures"
CONF = ROOT / "results" / "v2" / "cv" / "confirm_per_seed.csv"

# validated categorical slots 1-3 (dataviz reference palette, light mode)
BLUE, ORANGE, AQUA = "#2a78d6", "#eb6834", "#1baf7a"
INK, INK2, GRID = "#0b0b0b", "#52514e", "#d9d8d4"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.linewidth": 0.6, "mathtext.fontset": "stix"})


def box(ax, x, y, w, h, text, fc="#f3f2ef", ec=INK2, lw=0.8, bold=False):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.06",
                                fc=fc, ec=ec, lw=lw))
    ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=6.6, color=INK,
            fontweight="bold" if bold else "normal", linespacing=1.25)


def arrow(ax, p, q, text=None, color=INK2, toff=(0, 0.07), ls="-"):
    ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=0.8, color=color, linestyle=ls))
    if text:
        ax.text((p[0] + q[0]) / 2 + toff[0], (p[1] + q[1]) / 2 + toff[1], text, ha="center", va="bottom",
                fontsize=5.8, color=color, style="italic")


def architecture():
    fig, ax = plt.subplots(figsize=(3.45, 2.85), dpi=300)
    ax.set_xlim(0, 10)
    ax.set_ylim(0, 8.2)
    ax.axis("off")
    box(ax, 0.1, 6.8, 2.3, 1.1, "Incoming\ntransaction $v$\n(features $x_v$)")
    box(ax, 3.1, 6.8, 2.6, 1.1, "Stage 1: MLP\n$p_M(v)$, node only", fc="#e6eefa", ec=BLUE, bold=True)
    box(ax, 6.4, 6.8, 3.0, 1.1, "Suspicion gate\n$p_M(v) \\geq \\tau_f$ ?")
    arrow(ax, (2.4, 7.35), (3.1, 7.35))
    arrow(ax, (5.7, 7.35), (6.4, 7.35))
    box(ax, 6.4, 4.7, 3.0, 1.2, "Not escalated (~90%)\n$s(v) = F_M(p_M)$\nno graph extraction")
    arrow(ax, (7.9, 6.8), (7.9, 5.9), "no", toff=(0.3, -0.12))
    box(ax, 0.1, 4.0, 2.8, 1.5, "ACE router\n$C(v)$: degree and\n1-hop density\n$\\rightarrow$ 1, 2 or 3 hops")
    box(ax, 3.3, 4.0, 2.5, 1.5, "Top-10 temporal\ncontext subgraph\n$\\mathcal{C}(v)$", fc="#fdeee6", ec=ORANGE)
    arrow(ax, (6.4, 6.95), (1.5, 5.5), color=ORANGE)
    ax.text(3.0, 6.45, "yes (~10%)", fontsize=5.8, color=ORANGE, style="italic", ha="center")
    arrow(ax, (2.9, 4.75), (3.3, 4.75))
    box(ax, 3.3, 1.9, 2.5, 1.3, "Stage 2:\nGraphSAGE\n$p_G(v)$", fc="#fdeee6", ec=ORANGE, bold=True)
    arrow(ax, (4.55, 4.0), (4.55, 3.2))
    box(ax, 6.4, 1.9, 3.0, 1.3, "Fusion\n$(1-w)\\,F_M + w\\,F_G$")
    arrow(ax, (5.8, 2.55), (6.4, 2.55))
    box(ax, 6.4, 0.1, 3.0, 1.0, "Ranked alert queue\nscore $s(v)$", fc="#e6eefa", ec=BLUE)
    arrow(ax, (7.9, 1.9), (7.9, 1.1))
    ax.plot([9.4, 9.75, 9.75], [5.3, 5.3, 0.6], color=INK2, lw=0.8)
    arrow(ax, (9.75, 0.6), (9.4, 0.6))
    ax.text(0.1, 0.6, "$F_M, F_G$: empirical CDFs of\nvalidation scores; $\\tau_f$, $f$, $w$\nfixed per fold on validation",
            fontsize=5.6, color=INK2, va="center")
    fig.savefig(FIG / "ace_cascade_architecture.png", bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def fold_means():
    df = pd.read_csv(CONF)
    return df.groupby(["fold", "policy"]).mean(numeric_only=True).reset_index()


def cost_vs_prauc(fm):
    agg = fm.groupby("policy")[["pr_auc", "nodes"]].mean()
    names = {"mlp": "MLP", "bidir_paper_h1": "Fixed-1", "fixed3": "Fixed-3", "random_matched": "Random-matched",
             "ace": "ACE GNN", "casc_mlp": "Cascade (MLP 2nd op.)", "casc_random": "Cascade (Random GNN)",
             "casc_ace": "ACE cascade (ours)"}
    off = {"casc_random": (4, -9), "casc_ace": (5, 3), "random_matched": (-5, 4), "ace": (4, -8)}
    ha = {"random_matched": "right"}
    fig, ax = plt.subplots(figsize=(3.45, 2.3), dpi=300)
    for p, lab in names.items():
        r = agg.loc[p]
        if p == "casc_ace":
            ax.scatter(r.nodes, r.pr_auc, s=60, marker="*", color=ORANGE, edgecolor="white", lw=0.6, zorder=4)
        elif p.startswith("casc"):
            ax.scatter(r.nodes, r.pr_auc, s=22, color=BLUE, edgecolor="white", lw=0.6, zorder=3)
        else:
            ax.scatter(r.nodes, r.pr_auc, s=22, color="#8a8984", edgecolor="white", lw=0.6, zorder=3)
        ax.annotate(lab, (r.nodes, r.pr_auc), fontsize=5.8, color=INK, xytext=off.get(p, (4, 3)),
                    textcoords="offset points", ha=ha.get(p, "left"))
    ax.set_xscale("log")
    ax.set_xticks([1, 2, 4, 8])
    ax.set_xticklabels(["1", "2", "4", "8"])
    ax.set_xlim(0.85, 13)
    ax.set_xlabel("Nodes processed per transaction (log scale)")
    ax.set_ylabel("PR-AUC (mean of 5 folds)")
    ax.grid(color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    fig.tight_layout()
    fig.savefig(FIG / "cost_vs_prauc.png")
    plt.close(fig)


def perfold(fm):
    series = [("mlp", "MLP", BLUE, ""), ("best_existing", "Best GNN (val.-selected)", ORANGE, "////"),
              ("casc_ace", "ACE cascade (ours)", AQUA, "\\\\\\\\")]
    piv = fm.pivot(index="fold", columns="policy", values="pr_auc")
    x = np.arange(len(piv.index))
    wbar = 0.26
    fig, ax = plt.subplots(figsize=(3.45, 2.1), dpi=300)
    for i, (p, lab, c, h) in enumerate(series):
        ax.bar(x + (i - 1) * (wbar + 0.02), piv[p], width=wbar, color=c, edgecolor="white", lw=0.6,
               hatch=h, label=lab, zorder=3)
    ax.set_xticks(x)
    ax.set_xticklabels([f"Fold {f}\n(t {a}–{b})" for f, (a, b) in
                        zip(piv.index, [(25, 29), (30, 34), (35, 39), (40, 44), (45, 49)])], fontsize=6)
    ax.set_ylabel("PR-AUC (mean of 3 seeds)")
    ax.set_ylim(0, 0.9)
    ax.grid(axis="y", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.legend(fontsize=5.8, frameon=False, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.12),
              handlelength=1.6, columnspacing=1.0)
    fig.tight_layout()
    fig.savefig(FIG / "perfold_prauc.png")
    plt.close(fig)


if __name__ == "__main__":
    plt.rcParams["hatch.color"] = "white"
    plt.rcParams["hatch.linewidth"] = 0.6
    architecture()
    fm = fold_means()
    cost_vs_prauc(fm)
    perfold(fm)
    print("figures written to", FIG)
