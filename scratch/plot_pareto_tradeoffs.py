import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from pathlib import Path

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
MASTER_CSV = ROOT / "results" / "final" / "per_seed_master.csv"
FIG_DIR = ROOT / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

df = pd.read_csv(MASTER_CSV)

# Aggregated data for plotting
plot_rows = []
for (arch, method), group in df.groupby(["architecture", "method"]):
    n_seeds = len(group)
    mean_nodes = group["avg_nodes"].mean()
    mean_lat = group["mean_latency_ms"].mean()
    mean_pr = group["pr_auc"].mean()
    std_pr = group["pr_auc"].std(ddof=1) if n_seeds > 1 else 0.0
    
    plot_rows.append({
        "architecture": arch,
        "method": method,
        "n_seeds": n_seeds,
        "mean_nodes": mean_nodes,
        "mean_latency_ms": mean_lat,
        "mean_pr_auc": mean_pr,
        "std_pr_auc": std_pr
    })

df_plot = pd.DataFrame(plot_rows)

print("=== PLOTTED DATA SUMMARY TABLE ===")
print(df_plot.to_string(index=False))

mlp_row = df_plot[df_plot["architecture"] == "MLP"].iloc[0]
mlp_pr = mlp_row["mean_pr_auc"]
print(f"\nMLP Node-Only Reference Line PR-AUC: {mlp_pr:.4f}")

plt.rcParams.update({
    "font.family": "serif",
    "font.size": 9,
    "axes.labelsize": 9.5,
    "axes.titlesize": 10.5,
    "xtick.labelsize": 8.5,
    "ytick.labelsize": 8.5,
    "legend.fontsize": 8,
    "figure.titlesize": 11,
})

architectures = ["GCN", "GraphSAGE", "GAT"]
markers = {
    "Fixed-1": ("o", "#1f77b4", "Fixed-1"),
    "Fixed-2": ("s", "#aec7e8", "Fixed-2 (1 seed)"),
    "Fixed-3": ("^", "#d62728", "Fixed-3"),
    "ACE": ("D", "#2ca02c", "ACE Adaptive"),
    "Random-matched": ("X", "#ff7f0e", "Random-matched"),
    "Full-graph": ("v", "#9467bd", "Full-graph")
}

y_min = 0.20
y_max = 0.48

# ----------------------------------------------------------------------
# FIGURE 1: PR-AUC vs Context Size (mean avg_nodes)
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 2.9), sharey=True, dpi=300)

for idx, arch in enumerate(architectures):
    ax = axes[idx]
    ax.set_title(f"{arch} Backbone", fontweight="bold", pad=8)
    
    # MLP Reference line
    ax.axhline(mlp_pr, color="#7f7f7f", linestyle="--", linewidth=1.2, label="MLP Node-only (1 seed)", zorder=1)
    
    arch_df = df_plot[df_plot["architecture"] == arch]
    
    for _, row in arch_df.iterrows():
        m = row["method"]
        if m in markers:
            shape, color, label_str = markers[m]
            
            # Draw Fixed-2 (single seed) without error bars
            yerr_val = row["std_pr_auc"] if row["n_seeds"] > 1 else None
            
            ax.errorbar(
                row["mean_nodes"], row["mean_pr_auc"],
                yerr=yerr_val,
                fmt=shape, color=color, ecolor=color, elinewidth=1.2, capsize=3, capthick=1.2,
                markersize=6.0, label=label_str, zorder=3
            )
            
            # Annotation text
            ann_text = f"{m} (1 seed)" if row["n_seeds"] == 1 else m
            
            offset_y = 0.012 if m in ["ACE", "Fixed-1"] else -0.018
            if arch == "GraphSAGE" and m == "Random-matched":
                offset_y = 0.012
            if arch == "GAT" and m == "Fixed-1":
                offset_y = 0.012
                
            ax.annotate(
                ann_text, (row["mean_nodes"], row["mean_pr_auc"]),
                textcoords="offset points", xytext=(0, 6 if offset_y > 0 else -10),
                ha="center", fontsize=7.0, fontweight="medium",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75)
            )

    ax.set_xlabel("Mean Processed Nodes", fontsize=9.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(1.0, 11.5)
    ax.grid(True, linestyle=":", alpha=0.6, zorder=0)
    
    if idx == 0:
        ax.set_ylabel("PR-AUC (Mean ± Sample Std)", fontsize=9.5)

handles, labels = axes[0].get_legend_handles_labels()
by_label = dict(zip(labels, handles))
fig.legend(by_label.values(), by_label.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=True, fontsize=8)

plt.tight_layout()
fig.subplots_adjust(top=0.84)
fig.savefig(FIG_DIR / "pareto_nodes.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "pareto_nodes.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved pareto_nodes.pdf and pareto_nodes.png")

# ----------------------------------------------------------------------
# FIGURE 2: PR-AUC vs Mean Latency (ms)
# ----------------------------------------------------------------------
fig, axes = plt.subplots(1, 3, figsize=(7.2, 3.1), sharey=True, dpi=300)

for idx, arch in enumerate(architectures):
    ax = axes[idx]
    ax.set_title(f"{arch} Backbone", fontweight="bold", pad=8)
    
    # MLP Reference line
    ax.axhline(mlp_pr, color="#7f7f7f", linestyle="--", linewidth=1.2, label="MLP Node-only (1 seed)", zorder=1)
    
    arch_df = df_plot[df_plot["architecture"] == arch]
    
    for _, row in arch_df.iterrows():
        m = row["method"]
        if m in markers:
            shape, color, label_str = markers[m]
            
            yerr_val = row["std_pr_auc"] if row["n_seeds"] > 1 else None
            
            ax.errorbar(
                row["mean_latency_ms"], row["mean_pr_auc"],
                yerr=yerr_val,
                fmt=shape, color=color, ecolor=color, elinewidth=1.2, capsize=3, capthick=1.2,
                markersize=6.0, label=label_str, zorder=3
            )
            
            ann_text = f"{m} (1 seed)" if row["n_seeds"] == 1 else m
            
            offset_y = 0.012 if m in ["ACE", "Fixed-1"] else -0.018
            if arch == "GraphSAGE" and m == "Random-matched":
                offset_y = 0.012
            if arch == "GAT" and m == "Fixed-1":
                offset_y = 0.012
                
            ax.annotate(
                ann_text, (row["mean_latency_ms"], row["mean_pr_auc"]),
                textcoords="offset points", xytext=(0, 6 if offset_y > 0 else -10),
                ha="center", fontsize=7.0, fontweight="medium",
                bbox=dict(boxstyle="round,pad=0.15", facecolor="white", edgecolor="none", alpha=0.75)
            )

    ax.set_xlabel("Mean Latency (ms)", fontsize=9.5)
    ax.set_ylim(y_min, y_max)
    ax.set_xlim(0.0, 10.5)
    ax.grid(True, linestyle=":", alpha=0.6, zorder=0)
    
    if idx == 0:
        ax.set_ylabel("PR-AUC (Mean ± Sample Std)", fontsize=9.5)

handles, labels = axes[0].get_legend_handles_labels()
by_label = dict(zip(labels, handles))
fig.legend(by_label.values(), by_label.keys(), loc="upper center", bbox_to_anchor=(0.5, 1.08), ncol=4, frameon=True, fontsize=8)

# Add caption note for unverified latency values
fig.text(0.5, -0.02, "* Note: Latency values are UNVERIFIED pending the fair benchmark.", ha="center", fontsize=8, fontstyle="italic", color="#555555")

plt.tight_layout()
fig.subplots_adjust(top=0.82, bottom=0.18)
fig.savefig(FIG_DIR / "pareto_latency.pdf", bbox_inches="tight")
fig.savefig(FIG_DIR / "pareto_latency.png", bbox_inches="tight", dpi=300)
plt.close(fig)
print("Saved pareto_latency.pdf and pareto_latency.png")
