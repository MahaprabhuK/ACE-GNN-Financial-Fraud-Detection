from pathlib import Path
import json
import pickle
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch_geometric.data import Data
from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel
from src.models.ace_gnn import subgraph_to_pyg
from src.ace.adaptive_context import (
    calculate_complexity,
    get_neighbors,
    score_neighbors,
    extract_adaptive_subgraph,
)

# ============================================================
# CONFIGURATION & SEEDS
# ============================================================

SEED = 42
SAMPLE_SIZE = 1500
TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
RESULTS_MODELS = PROJECT_ROOT / "results" / "models"
ABLATION_DIR = PROJECT_ROOT / "results" / "ace_ablation"

ABLATION_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 64)
print("CONTROLLED CONTEXT ABLATION EXPERIMENT")
print("Full-Graph vs Fixed 1-Hop vs Fixed 2-Hop vs Fixed 3-Hop vs ACE")
print("=" * 64)
print(f"Device : {device}")
if torch.cuda.is_available():
    print(f"GPU    : {torch.cuda.get_device_name(0)}")


# ============================================================
# LOAD DATA & GRAPH
# ============================================================

print("\nLoading transactions & graph...")
transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
    graph = pickle.load(f)

node_ids = list(graph.nodes())
node_to_index = {node_id: idx for idx, node_id in enumerate(node_ids)}

transactions = transactions[transactions["txId"].isin(node_to_index)].copy()
transactions["node_index"] = transactions["txId"].map(node_to_index)
transactions = transactions.sort_values("node_index").reset_index(drop=True)

labels = transactions["label"].values.astype(np.int64)
feature_columns = [f"feature_{i}" for i in range(1, 166)]
X_full = transactions[feature_columns].values.astype(np.float32)

# Canonical test split & stratified evaluation sample
train_idx, val_idx, test_idx = create_splits(labels)
test_labels = labels[test_idx]

rng = np.random.RandomState(SEED)
chosen = []
for class_val in (0, 1):
    class_indices = test_idx[test_labels == class_val]
    take = min(len(class_indices), SAMPLE_SIZE // 2)
    pick = rng.choice(class_indices, size=take, replace=False)
    chosen.extend(pick.tolist())

eval_indices = np.array(sorted(chosen))
eval_tx_ids = transactions.iloc[eval_indices]["txId"].astype(int).tolist()
eval_y = labels[eval_indices]

print(f"Eval Sample: {len(eval_tx_ids)} transactions ({(eval_y == 1).sum()} illicit, {(eval_y == 0).sum()} licit)")

# ============================================================
# LOAD MODEL BACKBONE
# ============================================================

model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
model.load_state_dict(torch.load(RESULTS_MODELS / "baseline_gcn.pt", map_location=device))
model.eval()


# ============================================================
# HELPER: EXTRACT FIXED-HOP SUBGRAPH
# ============================================================

def extract_fixed_hop_subgraph(graph, node_id, hops, top_k=10):
    neighbours = get_neighbors(graph, node_id, hops)
    scores = score_neighbors(graph, neighbours)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_nodes = [node_id] + [node for node, _ in ranked[:top_k]]
    subgraph = graph.subgraph(selected_nodes).copy()
    return subgraph


# ============================================================
# EXECUTE EXPERIMENT CONFIGURATIONS
# ============================================================

results = []
summary_data = {}

# ------------------------------------------------------------
# 1. FULL GRAPH GCN
# ------------------------------------------------------------
print("\n[1/5] Running Full-Graph GCN...")

source, target = [], []
for tx1, tx2 in graph.edges():
    if tx1 in node_to_index and tx2 in node_to_index:
        source.append(node_to_index[tx1])
        target.append(node_to_index[tx2])

edge_index_full = torch.tensor([source, target], dtype=torch.long)
x_full_tensor = torch.tensor(X_full, dtype=torch.float32)

full_data = Data(x=x_full_tensor, edge_index=edge_index_full).to(device)

if device.type == "cuda":
    torch.cuda.synchronize()
t0 = time.perf_counter()

with torch.no_grad():
    out_full = model(full_data.x, full_data.edge_index)
    probs_full_all = torch.softmax(out_full, dim=1)[:, 1].cpu().numpy()

if device.type == "cuda":
    torch.cuda.synchronize()
t_full = time.perf_counter() - t0

probs_full = probs_full_all[eval_indices]
preds_full = (probs_full >= 0.5).astype(int)

cm_full = confusion_matrix(eval_y, preds_full, labels=[0, 1])

full_metrics = {
    "method": "Full-Graph GCN",
    "roc_auc": float(roc_auc_score(eval_y, probs_full)),
    "pr_auc": float(average_precision_score(eval_y, probs_full)),
    "f1": float(f1_score(eval_y, preds_full, zero_division=0)),
    "precision": float(precision_score(eval_y, preds_full, zero_division=0)),
    "recall": float(recall_score(eval_y, preds_full, zero_division=0)),
    "accuracy": float(accuracy_score(eval_y, preds_full)),
    "cm_tn": int(cm_full[0, 0]),
    "cm_fp": int(cm_full[0, 1]),
    "cm_fn": int(cm_full[1, 0]),
    "cm_tp": int(cm_full[1, 1]),
    "avg_nodes": float(graph.number_of_nodes()),
    "median_nodes": float(graph.number_of_nodes()),
    "avg_edges": float(graph.number_of_edges()),
    "median_edges": float(graph.number_of_edges()),
    "total_time_s": float(t_full),
    "avg_latency_ms": float((t_full / len(eval_tx_ids)) * 1000),
}
results.append(full_metrics)

# ------------------------------------------------------------
# 2, 3, 4, 5. SUBGRAPH-BASED CONFIGURATIONS
# ------------------------------------------------------------

subgraph_configs = [
    ("Fixed-1-Hop GCN", "fixed", 1),
    ("Fixed-2-Hop GCN", "fixed", 2),
    ("Fixed-3-Hop GCN", "fixed", 3),
    ("ACE Adaptive GCN", "ace", None),
]

ace_hops_records = []
ace_complexity_records = []

for step_idx, (name, mode, hops_param) in enumerate(subgraph_configs, 2):
    print(f"\n[{step_idx}/5] Running {name}...")
    
    probs = []
    nodes_list = []
    edges_list = []
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    t0 = time.perf_counter()
    
    for tx_id in eval_tx_ids:
        if mode == "fixed":
            subgraph = extract_fixed_hop_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
        else:
            subgraph, complexity, hops = extract_adaptive_subgraph(graph, tx_id, top_k=TOP_K)
            ace_hops_records.append(hops)
            ace_complexity_records.append(complexity)
            
        nodes_list.append(subgraph.number_of_nodes())
        edges_list.append(subgraph.number_of_edges())
        
        pyg_data, _ = subgraph_to_pyg(subgraph)
        central_idx = list(subgraph.nodes()).index(tx_id)
        pyg_data = pyg_data.to(device)
        
        with torch.no_grad():
            out = model(pyg_data.x, pyg_data.edge_index)
            prob = torch.softmax(out, dim=1)[central_idx, 1].item()
            probs.append(prob)
            
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_elapsed = time.perf_counter() - t0
    
    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(eval_y, preds, labels=[0, 1])
    
    cfg_metrics = {
        "method": name,
        "roc_auc": float(roc_auc_score(eval_y, probs)),
        "pr_auc": float(average_precision_score(eval_y, probs)),
        "f1": float(f1_score(eval_y, preds, zero_division=0)),
        "precision": float(precision_score(eval_y, preds, zero_division=0)),
        "recall": float(recall_score(eval_y, preds, zero_division=0)),
        "accuracy": float(accuracy_score(eval_y, preds)),
        "cm_tn": int(cm[0, 0]),
        "cm_fp": int(cm[0, 1]),
        "cm_fn": int(cm[1, 0]),
        "cm_tp": int(cm[1, 1]),
        "avg_nodes": float(np.mean(nodes_list)),
        "median_nodes": float(np.median(nodes_list)),
        "avg_edges": float(np.mean(edges_list)),
        "median_edges": float(np.median(edges_list)),
        "total_time_s": float(t_elapsed),
        "avg_latency_ms": float((t_elapsed / len(eval_tx_ids)) * 1000),
    }
    results.append(cfg_metrics)

# ============================================================
# DISPLAY ABLATION TABLE
# ============================================================

df_results = pd.DataFrame(results)
print("\n" + "=" * 80)
print("FINAL CONTEXT ABLATION RESULTS TABLE")
print("=" * 80)
display_cols = ["method", "roc_auc", "pr_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "avg_latency_ms"]
print(df_results[display_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("=" * 80)

# Save metrics CSV & JSON
df_results.to_csv(ABLATION_DIR / "ablation_metrics.csv", index=False)

# ============================================================
# ACE ANALYSIS
# ============================================================

hop_counts = pd.Series(ace_hops_records).value_counts().to_dict()
tot_ace = len(ace_hops_records)

ace_stats = {
    "sample_size": tot_ace,
    "hop_percentages": {
        "1_hop_pct": round((hop_counts.get(1, 0) / tot_ace) * 100, 2),
        "2_hop_pct": round((hop_counts.get(2, 0) / tot_ace) * 100, 2),
        "3_hop_pct": round((hop_counts.get(3, 0) / tot_ace) * 100, 2),
    },
    "hop_counts": {
        "1_hop": hop_counts.get(1, 0),
        "2_hop": hop_counts.get(2, 0),
        "3_hop": hop_counts.get(3, 0),
    },
    "complexity_stats": {
        "mean": float(np.mean(ace_complexity_records)),
        "median": float(np.median(ace_complexity_records)),
        "min": float(np.min(ace_complexity_records)),
        "max": float(np.max(ace_complexity_records)),
    }
}

print("\nACE ADAPTIVE ROUTING BEHAVIOR:")
print(f"  1-Hop : {ace_stats['hop_percentages']['1_hop_pct']}% ({ace_stats['hop_counts']['1_hop']})")
print(f"  2-Hop : {ace_stats['hop_percentages']['2_hop_pct']}% ({ace_stats['hop_counts']['2_hop']})")
print(f"  3-Hop : {ace_stats['hop_percentages']['3_hop_pct']}% ({ace_stats['hop_counts']['3_hop']})")
print(f"  Complexity: Mean={ace_stats['complexity_stats']['mean']:.4f}, Median={ace_stats['complexity_stats']['median']:.4f}, Min={ace_stats['complexity_stats']['min']:.4f}, Max={ace_stats['complexity_stats']['max']:.4f}")

with open(ABLATION_DIR / "ablation_summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "metrics": results,
        "ace_behavior": ace_stats,
    }, f, indent=2)


# ============================================================
# GENERATE PUBLICATION FIGURES
# ============================================================

colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
methods = df_results["method"].tolist()

# Figure 1: Accuracy Comparison
fig, ax = plt.subplots(figsize=(8, 4.8))
x_indices = np.arange(len(methods))
width = 0.25

ax.bar(x_indices - width, df_results["roc_auc"], width, label="ROC-AUC", color="#007aff")
ax.bar(x_indices, df_results["pr_auc"], width, label="PR-AUC", color="#34c759")
ax.bar(x_indices + width, df_results["f1"], width, label="F1 Score", color="#ff9500")

ax.set_xticks(x_indices)
ax.set_xticklabels(methods, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0.70, 1.0)
ax.set_title("Figure 1: Accuracy Comparison across Context Configurations", fontsize=11, fontweight="bold")
ax.legend(frameon=True, facecolor="white", edgecolor="none")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ABLATION_DIR / "fig1_accuracy_comparison.png", dpi=200)
plt.close(fig)

# Figure 2: Computation Comparison (Subgraph Avg Nodes & Edges)
sub_df = df_results[df_results["method"] != "Full-Graph GCN"].copy()
sub_methods = sub_df["method"].tolist()

fig, ax1 = plt.subplots(figsize=(7, 4.5))
x_sub = np.arange(len(sub_methods))
w = 0.35

rects1 = ax1.bar(x_sub - w/2, sub_df["avg_nodes"], w, label="Avg Nodes", color="#5856d6")
rects2 = ax1.bar(x_sub + w/2, sub_df["avg_edges"], w, label="Avg Edges", color="#ff2d55")

ax1.set_xticks(x_sub)
ax1.set_xticklabels(sub_methods, rotation=15, ha="right", fontsize=9)
ax1.set_ylabel("Count")
ax1.set_title("Figure 2: Computational Scope per Transaction Subgraph", fontsize=11, fontweight="bold")
ax1.legend(frameon=True)
ax1.spines[["top", "right"]].set_visible(False)

for r in rects1:
    h = r.get_height()
    ax1.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
for r in rects2:
    h = r.get_height()
    ax1.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)

fig.tight_layout()
fig.savefig(ABLATION_DIR / "fig2_computation_comparison.png", dpi=200)
plt.close(fig)

# Figure 3: ACE Hop Distribution
fig, ax = plt.subplots(figsize=(6, 4))
labels_pie = ['1-Hop (Low Comp.)', '2-Hop (Med Comp.)', '3-Hop (High Comp.)']
sizes = [ace_stats['hop_counts']['1_hop'], ace_stats['hop_counts']['2_hop'], ace_stats['hop_counts']['3_hop']]
colors_pie = ['#34c759', '#ff9500', '#ff3b30']

wedges, texts, autotexts = ax.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=140, colors=colors_pie, textprops=dict(color="black", fontsize=9))
for at in autotexts:
    at.set_fontsize(9)
    at.set_weight("bold")
ax.set_title("Figure 3: ACE Adaptive Hop Depth Distribution", fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(ABLATION_DIR / "fig3_ace_hop_distribution.png", dpi=200)
plt.close(fig)

# Figure 4: Accuracy vs Computation Trade-off (ROC-AUC vs Avg Nodes)
fig, ax = plt.subplots(figsize=(6.5, 4.5))
for idx, row in sub_df.iterrows():
    ax.scatter(row["avg_nodes"], row["roc_auc"], s=140, color=colors[idx % len(colors)], label=row["method"], zorder=5)
    ax.annotate(row["method"], (row["avg_nodes"], row["roc_auc"]), xytext=(6, 4), textcoords="offset points", fontsize=9)

ax.set_xlabel("Average Nodes Processed per Transaction")
ax.set_ylabel("ROC-AUC")
ax.set_title("Figure 4: Accuracy vs. Computation Trade-Off", fontsize=11, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(ABLATION_DIR / "fig4_accuracy_vs_cost.png", dpi=200)
plt.close(fig)

print(f"\nArtifacts generated in {ABLATION_DIR}:")
print("  - ablation_metrics.csv")
print("  - ablation_summary.json")
print("  - fig1_accuracy_comparison.png")
print("  - fig2_computation_comparison.png")
print("  - fig3_ace_hop_distribution.png")
print("  - fig4_accuracy_vs_cost.png")
