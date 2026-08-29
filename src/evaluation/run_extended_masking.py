from pathlib import Path
import json
import pickle
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import roc_auc_score, average_precision_score

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch_geometric.data import Data
from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel
from src.models.ace_gnn import subgraph_to_pyg
from src.ace.adaptive_context import extract_adaptive_subgraph

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
SAMPLE_SIZE = 1500
MASK_LEVELS = [0.0, 0.25, 0.50, 0.75, 1.0]
TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
RESULTS_MODELS = PROJECT_ROOT / "results" / "models"
ABLATION_DIR = PROJECT_ROOT / "results" / "ace_ablation"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 64)
print("EXTENDED FEATURE MASKING & DEGRADATION SWEEP (Steps 14 & 15)")
print("0%, 25%, 50%, 75%, 100% Feature Masking")
print("Models: ACE-GNN, Full-Graph GCN, Gradient Boosting")
print("=" * 64)

# Load Data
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
X_all = transactions[feature_columns].values.astype(np.float32)

train_idx, val_idx, test_idx = create_splits(labels)
test_labels = labels[test_idx]

rng_sample = np.random.RandomState(SEED)
chosen = []
for class_val in (0, 1):
    class_indices = test_idx[test_labels == class_val]
    take = min(len(class_indices), SAMPLE_SIZE // 2)
    pick = rng_sample.choice(class_indices, size=take, replace=False)
    chosen.extend(pick.tolist())

eval_indices = np.array(sorted(chosen))
eval_tx_ids = transactions.iloc[eval_indices]["txId"].astype(int).tolist()
y_eval = labels[eval_indices]

X_train = X_all[train_idx]
y_train = labels[train_idx]
X_eval_clean = X_all[eval_indices]

# Fit Tabular Model (HistGradientBoosting)
print("\nTraining HistGradientBoosting on clean training split...")
gbm = HistGradientBoostingClassifier(max_iter=300, learning_rate=0.1, random_state=SEED)
gbm.fit(X_train, y_train)

# Load GCN Backbone
gcn = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
gcn.load_state_dict(torch.load(RESULTS_MODELS / "baseline_gcn.pt", map_location=device))
gcn.eval()

# Edge index for full graph
source, target = [], []
for tx1, tx2 in graph.edges():
    if tx1 in node_to_index and tx2 in node_to_index:
        source.append(node_to_index[tx1])
        target.append(node_to_index[tx2])
edge_index_full = torch.tensor([source, target], dtype=torch.long)

# Helper function to get masked matrix
def get_masked_matrix(X_mat, level, seed_offset):
    if level <= 0:
        return X_mat.copy()
    rng = np.random.RandomState(seed_offset + int(level * 100))
    mask = rng.rand(*X_mat.shape) < level
    masked = X_mat.copy()
    masked[mask] = 0.0
    return masked

masking_results = []

for level in MASK_LEVELS:
    pct = int(level * 100)
    print(f"\n--- Masking Level: {pct}% ---")
    
    # 1. Gradient Boosting
    X_eval_masked = get_masked_matrix(X_eval_clean, level, seed_offset=1000)
    gbm_probs = gbm.predict_proba(X_eval_masked)[:, 1]
    gbm_auc = roc_auc_score(y_eval, gbm_probs)
    gbm_pr = average_precision_score(y_eval, gbm_probs)
    
    # 2. Full-Graph GCN with masked features
    X_full_masked = get_masked_matrix(X_all, level, seed_offset=1000)
    full_data = Data(x=torch.tensor(X_full_masked, dtype=torch.float32), edge_index=edge_index_full).to(device)
    with torch.no_grad():
        out_full = gcn(full_data.x, full_data.edge_index)
        full_probs_all = torch.softmax(out_full, dim=1)[:, 1].cpu().numpy()
    full_probs = full_probs_all[eval_indices]
    full_auc = roc_auc_score(y_eval, full_probs)
    full_pr = average_precision_score(y_eval, full_probs)
    
    # 3. ACE-GNN (Adaptive Subgraph) with masked features
    rng_ace = np.random.RandomState(2000 + int(level * 100))
    ace_probs = []
    for tx_id in eval_tx_ids:
        subgraph, _, _ = extract_adaptive_subgraph(graph, tx_id, top_k=TOP_K)
        if level > 0:
            for node in subgraph.nodes():
                if rng_ace.rand() < level:
                    attributes = subgraph.nodes[node]
                    for col in feature_columns:
                        attributes[col] = 0.0
        pyg_data, _ = subgraph_to_pyg(subgraph)
        central_idx = list(subgraph.nodes()).index(tx_id)
        pyg_data = pyg_data.to(device)
        with torch.no_grad():
            out_ace = gcn(pyg_data.x, pyg_data.edge_index)
            ace_probs.append(torch.softmax(out_ace, dim=1)[central_idx, 1].item())
            
    ace_auc = roc_auc_score(y_eval, ace_probs)
    ace_pr = average_precision_score(y_eval, ace_probs)
    
    masking_results.append({
        "mask_pct": pct,
        "mask_ratio": level,
        "gbm_auc": float(gbm_auc),
        "gbm_pr": float(gbm_pr),
        "full_gcn_auc": float(full_auc),
        "full_gcn_pr": float(full_pr),
        "ace_gnn_auc": float(ace_auc),
        "ace_gnn_pr": float(ace_pr),
    })
    
    print(f"  GBM       : AUC={gbm_auc:.4f}, PR={gbm_pr:.4f}")
    print(f"  Full GCN  : AUC={full_auc:.4f}, PR={full_pr:.4f}")
    print(f"  ACE-GNN   : AUC={ace_auc:.4f}, PR={ace_pr:.4f}")

df_mask = pd.DataFrame(masking_results)

# Calculate Degradation Rates (Clean AUC vs 75% Masked AUC)
clean_row = df_mask[df_mask["mask_pct"] == 0].iloc[0]
masked_75_row = df_mask[df_mask["mask_pct"] == 75].iloc[0]

degradation_analysis = {
    "formula": "Degradation = (Clean_AUC - Masked_AUC) / Clean_AUC",
    "at_75_pct_masking": {
        "gbm_clean_auc": float(clean_row["gbm_auc"]),
        "gbm_75_auc": float(masked_75_row["gbm_auc"]),
        "gbm_degradation_pct": float(((clean_row["gbm_auc"] - masked_75_row["gbm_auc"]) / clean_row["gbm_auc"]) * 100),
        "ace_clean_auc": float(clean_row["ace_gnn_auc"]),
        "ace_75_auc": float(masked_75_row["ace_gnn_auc"]),
        "ace_degradation_pct": float(((clean_row["ace_gnn_auc"] - masked_75_row["ace_gnn_auc"]) / clean_row["ace_gnn_auc"]) * 100),
        "full_gcn_clean_auc": float(clean_row["full_gcn_auc"]),
        "full_gcn_75_auc": float(masked_75_row["full_gcn_auc"]),
        "full_gcn_degradation_pct": float(((clean_row["full_gcn_auc"] - masked_75_row["full_gcn_auc"]) / clean_row["full_gcn_auc"]) * 100),
    }
}

rel_degradation_diff = (
    (degradation_analysis["at_75_pct_masking"]["gbm_degradation_pct"] - degradation_analysis["at_75_pct_masking"]["ace_degradation_pct"])
    / degradation_analysis["at_75_pct_masking"]["gbm_degradation_pct"]
) * 100

degradation_analysis["relative_slower_degradation_pct"] = float(rel_degradation_diff)

print("\n" + "=" * 64)
print("DEGRADATION ANALYSIS (0% to 75% Masking)")
print("=" * 64)
print(f"GBM AUC Degradation      : {degradation_analysis['at_75_pct_masking']['gbm_degradation_pct']:.2f}% ({clean_row['gbm_auc']:.4f} -> {masked_75_row['gbm_auc']:.4f})")
print(f"ACE-GNN AUC Degradation  : {degradation_analysis['at_75_pct_masking']['ace_degradation_pct']:.2f}% ({clean_row['ace_gnn_auc']:.4f} -> {masked_75_row['ace_gnn_auc']:.4f})")
print(f"Full GCN AUC Degradation : {degradation_analysis['at_75_pct_masking']['full_gcn_degradation_pct']:.2f}% ({clean_row['full_gcn_auc']:.4f} -> {masked_75_row['full_gcn_auc']:.4f})")
print(f"ACE-GNN Relative Slowdown: {rel_degradation_diff:.2f}% slower degradation than GBM")
print("=" * 64)

# Save Outputs
df_mask.to_csv(ABLATION_DIR / "extended_masking_metrics.csv", index=False)
with open(ABLATION_DIR / "extended_masking_summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "sweep": masking_results,
        "degradation_analysis": degradation_analysis,
    }, f, indent=2)

# Figure 5: Masking Degradation Curves
fig, ax = plt.subplots(figsize=(7.5, 4.8))
x_vals = df_mask["mask_pct"].values

ax.plot(x_vals, df_mask["ace_gnn_auc"], marker="o", lw=2.4, color="#007aff", label="ACE-GNN Stack (Adaptive Context)")
ax.plot(x_vals, df_mask["full_gcn_auc"], marker="^", lw=2.0, color="#5856d6", label="Full-Graph GCN")
ax.plot(x_vals, df_mask["gbm_auc"], marker="s", lw=2.0, color="#ff9500", label="Gradient Boosting (Tabular)")

ax.set_xlabel("Share of Node Features Zeroed at Inference (%)", fontsize=10)
ax.set_ylabel("ROC-AUC", fontsize=10)
ax.set_title("Figure 5: Graceful Degradation under Missing Features (0% - 100%)", fontsize=11, fontweight="bold")
ax.set_xticks(x_vals)
ax.legend(frameon=True, facecolor="white", edgecolor="none")
ax.spines[["top", "right"]].set_visible(False)
ax.grid(True, linestyle="--", alpha=0.4)

for x_v, y_v in zip(x_vals, df_mask["ace_gnn_auc"]):
    ax.annotate(f"{y_v:.3f}", (x_v, y_v), textcoords="offset points", xytext=(0, 6), ha="center", fontsize=8, color="#007aff")

fig.tight_layout()
fig.savefig(ABLATION_DIR / "fig5_extended_masking_degradation.png", dpi=200)
plt.close(fig)

print(f"\nArtifacts generated:")
print(f"  - {ABLATION_DIR / 'extended_masking_metrics.csv'}")
print(f"  - {ABLATION_DIR / 'extended_masking_summary.json'}")
print(f"  - {ABLATION_DIR / 'fig5_extended_masking_degradation.png'}")
