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
import torch.nn.functional as F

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
from torch_geometric.loader import DataLoader

from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel
from src.ace.adaptive_context import (
    calculate_complexity,
    get_neighbors,
    score_neighbors,
)

# ============================================================
# CONFIGURATION & REPRODUCIBILITY
# ============================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 100
TOP_K = 10
SAMPLE_SIZE = 1500

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "context_training_ablation"
OUTPUT_DIR = PROJECT_ROOT / "results" / "threshold_sensitivity"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 64)
print("RETRAINED THRESHOLD-CALIBRATED ACE-GNN EXPERIMENT")
print("Training ACE-GNN under Training-Derived Quantiles (T1=0.0851, T2=0.1613)")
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

# Canonical splits
train_idx, val_idx, test_idx = create_splits(labels)

# Evaluation sample (identical 1,432 test sample)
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
eval_y = labels[eval_indices]

print(f"Dataset splits: Train={len(train_idx):,}, Val={len(val_idx):,}, Test={len(test_idx):,}")
print(f"Evaluation Sample: {len(eval_tx_ids)} transactions ({(eval_y == 1).sum()} illicit, {(eval_y == 0).sum()} licit)")

# Class weighting for loss
train_y = labels[train_idx]
class_counts = torch.bincount(torch.tensor(train_y, dtype=torch.long), minlength=2)
class_weights = (class_counts.sum() / (2.0 * class_counts.float())).to(device)


# ============================================================
# COMPUTE THRESHOLDS ON TRAINING SET ONLY (ZERO LEAKAGE)
# ============================================================

print("\nVerifying complexity quantiles on TRAINING set transactions...")
train_complexities = []
for idx in train_idx:
    tx_id = int(transactions.iloc[idx]["txId"])
    c_val = calculate_complexity(graph, tx_id)
    train_complexities.append(c_val)

train_complexities = np.array(train_complexities)
T1_CALIBRATED = float(np.percentile(train_complexities, 33.333))
T2_CALIBRATED = float(np.percentile(train_complexities, 66.667))

print(f"Derived Thresholds from Training Set:")
print(f"  T1 (33rd Percentile) : {T1_CALIBRATED:.4f}")
print(f"  T2 (66th Percentile) : {T2_CALIBRATED:.4f}")


# ============================================================
# HELPER: RECALIBRATED SUBGRAPH EXTRACTION & PYG CONVERSION
# ============================================================

def extract_recalibrated_ace_subgraph(graph, node_id, top_k=10):
    comp = calculate_complexity(graph, node_id)
    if comp < T1_CALIBRATED:
        hops = 1
    elif comp < T2_CALIBRATED:
        hops = 2
    else:
        hops = 3
        
    neighbours = get_neighbors(graph, node_id, hops)
    scores = score_neighbors(graph, neighbours)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_nodes = [node_id] + [node for node, _ in ranked[:top_k]]
    subgraph = graph.subgraph(selected_nodes).copy()
    return subgraph, comp, hops

def subgraph_to_pyg_with_central(subgraph, central_node):
    nodes = list(subgraph.nodes())
    node_to_local_idx = {node: idx for idx, node in enumerate(nodes)}
    
    features = []
    for node in nodes:
        attributes = subgraph.nodes[node]
        features.append([float(attributes[col]) for col in feature_columns])
        
    x = torch.tensor(features, dtype=torch.float32)
    
    source, target = [], []
    for u, v in subgraph.edges():
        source.append(node_to_local_idx[u])
        target.append(node_to_local_idx[v])
        
    if source:
        edge_index = torch.tensor([source, target], dtype=torch.long)
    else:
        edge_index = torch.empty((2, 0), dtype=torch.long)
        
    central_idx = node_to_local_idx[central_node]
    data = Data(x=x, edge_index=edge_index, central_index=torch.tensor(central_idx, dtype=torch.long))
    return data

def build_recalibrated_dataset(indices, name):
    print(f"\nBuilding Recalibrated ACE PyG dataset for {name} ({len(indices):,} transactions)...")
    t0 = time.perf_counter()
    dataset = []
    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])
        subgraph, comp, hops = extract_recalibrated_ace_subgraph(graph, tx_id, top_k=TOP_K)
        data = subgraph_to_pyg_with_central(subgraph, tx_id)
        data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(data)
    print(f"{name} dataset built in {time.perf_counter() - t0:.2f}s")
    return dataset


# ============================================================
# 1. RETRAIN ACE MODEL UNDER P33/P66 THRESHOLDS
# ============================================================

print("\n" + "=" * 64)
print("TRAINING RECALIBRATED ACE MODEL (ace_gnn_p33_p66.pt)")
print("=" * 64)

train_ds = build_recalibrated_dataset(train_idx, "TRAIN")
val_ds = build_recalibrated_dataset(val_idx, "VALIDATION")

train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

model_p33 = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
optimizer_p33 = torch.optim.Adam(model_p33.parameters(), lr=0.01, weight_decay=5e-4)

best_val_auc_p33 = 0.0
t_start_train = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    model_p33.train()
    total_loss = 0.0
    for batch in train_loader:
        batch = batch.to(device)
        optimizer_p33.zero_grad()
        out = model_p33(batch.x, batch.edge_index)
        pred_central = out[batch.central_index]
        loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
        loss.backward()
        optimizer_p33.step()
        total_loss += loss.item() * batch.num_graphs
        
    if epoch % 20 == 0 or epoch == 1:
        model_p33.eval()
        val_probs, val_y_list = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model_p33(batch.x, batch.edge_index)
                pred_central = out[batch.central_index]
                probs_b = torch.softmax(pred_central, dim=1)[:, 1].cpu().numpy()
                val_probs.extend(probs_b)
                val_y_list.extend(batch.y.cpu().numpy())
        val_auc = roc_auc_score(val_y_list, val_probs)
        if val_auc > best_val_auc_p33:
            best_val_auc_p33 = val_auc
        avg_loss = total_loss / len(train_ds)
        print(f"Epoch {epoch:>3d}/100 | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")

train_time = time.perf_counter() - t_start_train
ckpt_path = OUTPUT_DIR / "ace_gnn_p33_p66.pt"
torch.save(model_p33.state_dict(), ckpt_path)
print(f"Saved checkpoint: {ckpt_path} (Training time: {train_time:.2f}s | Best Val ROC-AUC: {best_val_auc_p33:.4f})")


# ============================================================
# 2. EVALUATION OF RETRAINED RECALIBRATED MODEL
# ============================================================

print("\n" + "=" * 64)
print("EVALUATING RETRAINED RECALIBRATED ACE MODEL ON TEST SAMPLE")
print("=" * 64)

model_p33.eval()

eval_probs = []
nodes_list = []
edges_list = []
ctx_times = []
gcn_times = []
e2e_times = []
hop_counts = {1: 0, 2: 0, 3: 0}
complexity_list = []

for tx_id in eval_tx_ids:
    t_ctx0 = time.perf_counter()
    subgraph, comp, h_assigned = extract_recalibrated_ace_subgraph(graph, tx_id, top_k=TOP_K)
    t_ctx = (time.perf_counter() - t_ctx0) * 1000.0
    
    hop_counts[h_assigned] += 1
    complexity_list.append(comp)
    nodes_list.append(subgraph.number_of_nodes())
    edges_list.append(subgraph.number_of_edges())
    
    pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id).to(device)
    
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gcn0 = time.perf_counter()
    
    with torch.no_grad():
        out = model_p33(pyg_data.x, pyg_data.edge_index)
        prob = torch.softmax(out, dim=1)[pyg_data.central_index, 1].item()
        
    if device.type == "cuda":
        torch.cuda.synchronize()
    t_gcn = (time.perf_counter() - t_gcn0) * 1000.0
    
    eval_probs.append(prob)
    ctx_times.append(t_ctx)
    gcn_times.append(t_gcn)
    e2e_times.append(t_ctx + t_gcn)

eval_probs = np.array(eval_probs)
preds = (eval_probs >= 0.5).astype(int)
cm = confusion_matrix(eval_y, preds, labels=[0, 1])

rec_recalibrated = {
    "model": "Recalibrated ACE GCN (Retrained)",
    "training_context": f"Adaptive P33/P66 ({T1_CALIBRATED:.2f}, {T2_CALIBRATED:.2f})",
    "roc_auc": float(roc_auc_score(eval_y, eval_probs)),
    "pr_auc": float(average_precision_score(eval_y, eval_probs)),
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
    "context_time_ms": float(np.mean(ctx_times)),
    "gcn_time_ms": float(np.mean(gcn_times)),
    "end_to_end_latency_ms": float(np.mean(e2e_times)),
    "pct_1hop": round((hop_counts[1] / len(eval_tx_ids)) * 100.0, 2),
    "pct_2hop": round((hop_counts[2] / len(eval_tx_ids)) * 100.0, 2),
    "pct_3hop": round((hop_counts[3] / len(eval_tx_ids)) * 100.0, 2),
    "mean_complexity": round(float(np.mean(complexity_list)), 4),
    "median_complexity": round(float(np.median(complexity_list)), 4),
}


# ============================================================
# 3. LOAD PREVIOUS BASELINES & GENERATE COMPARISON TABLE
# ============================================================

df_prev = pd.read_csv(MODEL_DIR / "training_ablation_metrics.csv")
orig_ace_row = df_prev[df_prev["model"] == "ACE Adaptive GCN"].iloc[0].to_dict()

# Direct Comparison Table: Original ACE vs Recalibrated ACE
comp_table = [
    {"Metric": "ROC-AUC", "Original ACE (0.30, 0.60)": round(orig_ace_row["roc_auc"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["roc_auc"], 4), "Difference": round(rec_recalibrated["roc_auc"] - orig_ace_row["roc_auc"], 4)},
    {"Metric": "PR-AUC", "Original ACE (0.30, 0.60)": round(orig_ace_row["pr_auc"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["pr_auc"], 4), "Difference": round(rec_recalibrated["pr_auc"] - orig_ace_row["pr_auc"], 4)},
    {"Metric": "F1 Score", "Original ACE (0.30, 0.60)": round(orig_ace_row["f1"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["f1"], 4), "Difference": round(rec_recalibrated["f1"] - orig_ace_row["f1"], 4)},
    {"Metric": "Precision", "Original ACE (0.30, 0.60)": round(orig_ace_row["precision"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["precision"], 4), "Difference": round(rec_recalibrated["precision"] - orig_ace_row["precision"], 4)},
    {"Metric": "Recall", "Original ACE (0.30, 0.60)": round(orig_ace_row["recall"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["recall"], 4), "Difference": round(rec_recalibrated["recall"] - orig_ace_row["recall"], 4)},
    {"Metric": "Avg Nodes", "Original ACE (0.30, 0.60)": round(orig_ace_row["avg_nodes"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["avg_nodes"], 4), "Difference": round(rec_recalibrated["avg_nodes"] - orig_ace_row["avg_nodes"], 4)},
    {"Metric": "Avg Edges", "Original ACE (0.30, 0.60)": round(orig_ace_row["avg_edges"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["avg_edges"], 4), "Difference": round(rec_recalibrated["avg_edges"] - orig_ace_row["avg_edges"], 4)},
    {"Metric": "End-to-End Latency (ms)", "Original ACE (0.30, 0.60)": round(orig_ace_row["end_to_end_time_ms"], 4), "Recalibrated ACE (0.0851, 0.1613)": round(rec_recalibrated["end_to_end_latency_ms"], 4), "Difference": round(rec_recalibrated["end_to_end_latency_ms"] - orig_ace_row["end_to_end_time_ms"], 4)},
]

df_comp = pd.DataFrame(comp_table)
df_comp.to_csv(OUTPUT_DIR / "retrained_ace_metrics.csv", index=False)

print("\n" + "=" * 80)
print("DIRECT COMPARISON: ORIGINAL ACE vs RETRAINED RECALIBRATED ACE")
print("=" * 80)
print(df_comp.to_string(index=False))
print("=" * 80)

# Full Multi-Baseline Table
full_eval_records = df_prev.to_dict("records")
# Add recalibrated ACE record
rec_formatted = {
    "model": "Recalibrated ACE (Retrained)",
    "training_context": "Adaptive P33/P66",
    "roc_auc": rec_recalibrated["roc_auc"],
    "pr_auc": rec_recalibrated["pr_auc"],
    "f1": rec_recalibrated["f1"],
    "precision": rec_recalibrated["precision"],
    "recall": rec_recalibrated["recall"],
    "accuracy": rec_recalibrated["accuracy"],
    "cm_tn": rec_recalibrated["cm_tn"],
    "cm_fp": rec_recalibrated["cm_fp"],
    "cm_fn": rec_recalibrated["cm_fn"],
    "cm_tp": rec_recalibrated["cm_tp"],
    "avg_nodes": rec_recalibrated["avg_nodes"],
    "median_nodes": rec_recalibrated["median_nodes"],
    "avg_edges": rec_recalibrated["avg_edges"],
    "median_edges": rec_recalibrated["median_edges"],
    "context_time_ms": rec_recalibrated["context_time_ms"],
    "gcn_time_ms": rec_recalibrated["gcn_time_ms"],
    "end_to_end_time_ms": rec_recalibrated["end_to_end_latency_ms"],
}
full_eval_records.append(rec_formatted)
df_multi_all = pd.DataFrame(full_eval_records)

print("\n" + "=" * 94)
print("MULTI-BASELINE TABLE (INCLUDING RETRAINED RECALIBRATED ACE)")
print("=" * 94)
disp_cols = ["model", "training_context", "roc_auc", "pr_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "end_to_end_time_ms"]
print(df_multi_all[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("=" * 94)


# ============================================================
# 4. GENERATE COMPARISON FIGURE
# ============================================================

fig, axs = plt.subplots(1, 3, figsize=(12, 4))

b_models = df_multi_all["model"].tolist()
x_m = np.arange(len(b_models))

# Panel 1: ROC-AUC
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd", "#8c564b"]
bars1 = axs[0].bar(x_m, df_multi_all["roc_auc"], color=colors, width=0.5)
axs[0].set_xticks(x_m)
axs[0].set_xticklabels(b_models, rotation=25, ha="right", fontsize=8)
axs[0].set_ylabel("ROC-AUC")
axs[0].set_ylim(0.90, 0.97)
axs[0].set_title("A. ROC-AUC Comparison", fontsize=10, fontweight="bold")
axs[0].spines[["top", "right"]].set_visible(False)
for bar in bars1:
    yv = bar.get_height()
    axs[0].text(bar.get_x() + bar.get_width()/2, yv + 0.001, f"{yv:.4f}", ha='center', va='bottom', fontsize=7.5)

# Panel 2: Average Nodes Processed
bars2 = axs[1].bar(x_m[1:], df_multi_all["avg_nodes"].iloc[1:], color=colors[1:], width=0.5)
axs[1].set_xticks(x_m[1:])
axs[1].set_xticklabels(b_models[1:], rotation=25, ha="right", fontsize=8)
axs[1].set_ylabel("Average Nodes / Tx")
axs[1].set_title("B. Context Graph Size", fontsize=10, fontweight="bold")
axs[1].spines[["top", "right"]].set_visible(False)
for bar in bars2:
    yv = bar.get_height()
    axs[1].text(bar.get_x() + bar.get_width()/2, yv + 0.1, f"{yv:.2f}", ha='center', va='bottom', fontsize=7.5)

# Panel 3: End-to-End Latency
bars3 = axs[2].bar(x_m[1:], df_multi_all["end_to_end_time_ms"].iloc[1:], color=colors[1:], width=0.5)
axs[2].set_xticks(x_m[1:])
axs[2].set_xticklabels(b_models[1:], rotation=25, ha="right", fontsize=8)
axs[2].set_ylabel("End-to-End Latency (ms)")
axs[2].set_title("C. Per-Tx Latency Profile", fontsize=10, fontweight="bold")
axs[2].spines[["top", "right"]].set_visible(False)
for bar in bars3:
    yv = bar.get_height()
    axs[2].text(bar.get_x() + bar.get_width()/2, yv + 0.05, f"{yv:.2f}", ha='center', va='bottom', fontsize=7.5)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "retrained_ace_comparison.png", dpi=200)
plt.close(fig)

print(f"\nRetraining & Evaluation complete. Artifacts saved in {OUTPUT_DIR}.")
