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
    get_neighbors,
    score_neighbors,
    extract_adaptive_subgraph,
)

# ============================================================
# CONFIGURATION & REPRODUCIBILITY
# ============================================================

SEED = 42
BATCH_SIZE = 64
EPOCHS = 100
TOP_K = 10
SAMPLE_SIZE = 1500

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
OUTPUT_DIR = PROJECT_ROOT / "results" / "context_training_ablation"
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
print("5-MODEL CONTEXT-SPECIFIC TRAINING CAMPAIGN")
print("Full-Graph GCN vs Fixed 1-Hop vs Fixed 2-Hop vs Fixed 3-Hop vs ACE")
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
X_all = transactions[feature_columns].values.astype(np.float32)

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
# HELPER: SUBGRAPH EXTRACTION & PYG CONVERSION
# ============================================================

def extract_fixed_hop_subgraph(graph, node_id, hops, top_k=10):
    neighbours = get_neighbors(graph, node_id, hops)
    scores = score_neighbors(graph, neighbours)
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected_nodes = [node_id] + [node for node, _ in ranked[:top_k]]
    return graph.subgraph(selected_nodes).copy()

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

def build_subgraph_dataset(indices, strategy_mode, hops_param=None):
    dataset = []
    for idx in indices:
        node_id = int(transactions.iloc[idx]["txId"])
        if strategy_mode == "fixed":
            subgraph = extract_fixed_hop_subgraph(graph, node_id, hops=hops_param, top_k=TOP_K)
        else:
            subgraph, _, _ = extract_adaptive_subgraph(graph, node_id, top_k=TOP_K)
            
        data = subgraph_to_pyg_with_central(subgraph, node_id)
        data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(data)
    return dataset


# ============================================================
# 1. TRAIN MODEL A: FULL-GRAPH GCN
# ============================================================

print("\n" + "=" * 64)
print("TRAINING MODEL A: Full-Graph GCN")
print("=" * 64)

source, target = [], []
for tx1, tx2 in graph.edges():
    if tx1 in node_to_index and tx2 in node_to_index:
        source.append(node_to_index[tx1])
        target.append(node_to_index[tx2])

edge_index_full = torch.tensor([source, target], dtype=torch.long)
full_pyg_data = Data(
    x=torch.tensor(X_all, dtype=torch.float32),
    edge_index=edge_index_full,
    y=torch.tensor(labels, dtype=torch.long),
).to(device)

model_full = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
optimizer_full = torch.optim.Adam(model_full.parameters(), lr=0.01, weight_decay=5e-4)

train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)

best_val_auc_full = 0.0
t_start_full = time.perf_counter()

for epoch in range(1, EPOCHS + 1):
    model_full.train()
    optimizer_full.zero_grad()
    out = model_full(full_pyg_data.x, full_pyg_data.edge_index)
    loss = F.cross_entropy(out[train_idx_t], full_pyg_data.y[train_idx_t], weight=class_weights)
    loss.backward()
    optimizer_full.step()
    
    if epoch % 20 == 0 or epoch == 1:
        model_full.eval()
        with torch.no_grad():
            val_out = model_full(full_pyg_data.x, full_pyg_data.edge_index)
            val_probs = torch.softmax(val_out, dim=1)[val_idx_t, 1].cpu().numpy()
            val_auc = roc_auc_score(labels[val_idx], val_probs)
            print(f"Epoch {epoch:>3d}/100 | Loss: {loss.item():.4f} | Val ROC-AUC: {val_auc:.4f}")

train_time_full = time.perf_counter() - t_start_full
torch.save(model_full.state_dict(), OUTPUT_DIR / "full_graph_gcn.pt")
print(f"Saved: {OUTPUT_DIR / 'full_graph_gcn.pt'} (Training time: {train_time_full:.2f}s)")


# ============================================================
# 2. TRAIN SUBGRAPH MODELS (Fixed 1, 2, 3 Hop & ACE)
# ============================================================

subgraph_model_specs = [
    ("Fixed-1-Hop GCN", "fixed_1hop_gcn.pt", "fixed", 1),
    ("Fixed-2-Hop GCN", "fixed_2hop_gcn.pt", "fixed", 2),
    ("Fixed-3-Hop GCN", "fixed_3hop_gcn.pt", "fixed", 3),
    ("ACE Adaptive GCN", "ace_gcn.pt", "ace", None),
]

for name, ckpt_name, mode, hops_param in subgraph_model_specs:
    print("\n" + "=" * 64)
    print(f"TRAINING MODEL: {name}")
    print("=" * 64)
    
    print(f"Building {name} PyG training & validation datasets...")
    t_ds_start = time.perf_counter()
    train_ds = build_subgraph_dataset(train_idx, mode, hops_param)
    val_ds = build_subgraph_dataset(val_idx, mode, hops_param)
    print(f"Datasets built in {time.perf_counter() - t_ds_start:.2f}s")
    
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
    
    sub_model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    sub_optimizer = torch.optim.Adam(sub_model.parameters(), lr=0.01, weight_decay=5e-4)
    
    t_sub_start = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        sub_model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            sub_optimizer.zero_grad()
            out = sub_model(batch.x, batch.edge_index)
            # Query predictions for central nodes of graphs in batch
            pred_central = out[batch.central_index]
            loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
            loss.backward()
            sub_optimizer.step()
            total_loss += loss.item() * batch.num_graphs
            
        if epoch % 20 == 0 or epoch == 1:
            sub_model.eval()
            val_probs, val_y_list = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = sub_model(batch.x, batch.edge_index)
                    pred_central = out[batch.central_index]
                    probs = torch.softmax(pred_central, dim=1)[:, 1].cpu().numpy()
                    val_probs.extend(probs)
                    val_y_list.extend(batch.y.cpu().numpy())
            val_auc = roc_auc_score(val_y_list, val_probs)
            avg_loss = total_loss / len(train_ds)
            print(f"Epoch {epoch:>3d}/100 | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}")
            
    train_time_sub = time.perf_counter() - t_sub_start
    torch.save(sub_model.state_dict(), OUTPUT_DIR / ckpt_name)
    print(f"Saved: {OUTPUT_DIR / ckpt_name} (Training time: {train_time_sub:.2f}s)")


# ============================================================
# 3. EVALUATION & MULTI-STAGE LATENCY PROFILING
# ============================================================

print("\n" + "=" * 64)
print("EVALUATING ALL 5 CONTEXT-SPECIFICALLY TRAINED MODELS")
print("=" * 64)

all_models = [
    ("Full-Graph GCN", "Full", OUTPUT_DIR / "full_graph_gcn.pt", "full", None),
    ("Fixed-1-Hop GCN", "1-Hop", OUTPUT_DIR / "fixed_1hop_gcn.pt", "fixed", 1),
    ("Fixed-2-Hop GCN", "2-Hop", OUTPUT_DIR / "fixed_2hop_gcn.pt", "fixed", 2),
    ("Fixed-3-Hop GCN", "3-Hop", OUTPUT_DIR / "fixed_3hop_gcn.pt", "fixed", 3),
    ("ACE Adaptive GCN", "Adaptive", OUTPUT_DIR / "ace_gcn.pt", "ace", None),
]

evaluation_records = []
ace_bucket_records = []

for name, ctx_label, ckpt_path, mode, hops_param in all_models:
    print(f"\nEvaluating {name}...")
    
    eval_model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    eval_model.load_state_dict(torch.load(ckpt_path, map_location=device))
    eval_model.eval()
    
    probs = []
    nodes_list = []
    edges_list = []
    ctx_times = []
    gcn_times = []
    e2e_times = []
    
    if mode == "full":
        # Full graph inference
        if device.type == "cuda":
            torch.cuda.synchronize()
        t0 = time.perf_counter()
        
        with torch.no_grad():
            out_full = eval_model(full_pyg_data.x, full_pyg_data.edge_index)
            probs_full_all = torch.softmax(out_full, dim=1)[:, 1].cpu().numpy()
            
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_full_inf = time.perf_counter() - t0
        
        probs = probs_full_all[eval_indices]
        gcn_latency_per_tx = (t_full_inf / len(eval_tx_ids)) * 1000.0
        
        nodes_list = [graph.number_of_nodes()] * len(eval_tx_ids)
        edges_list = [graph.number_of_edges()] * len(eval_tx_ids)
        ctx_times = [0.0] * len(eval_tx_ids)
        gcn_times = [gcn_latency_per_tx] * len(eval_tx_ids)
        e2e_times = [gcn_latency_per_tx] * len(eval_tx_ids)
        
    else:
        # Subgraph inference per transaction
        for tx_id in eval_tx_ids:
            # Stage A: Context Extraction Time
            t_ctx0 = time.perf_counter()
            if mode == "fixed":
                subgraph = extract_fixed_hop_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
            else:
                subgraph, complexity, hops = extract_adaptive_subgraph(graph, tx_id, top_k=TOP_K)
                ace_bucket_records.append({
                    "tx_id": tx_id,
                    "hops": hops,
                    "complexity": complexity,
                    "y_true": int(labels[node_to_index[tx_id]]),
                })
            t_ctx = (time.perf_counter() - t_ctx0) * 1000.0
            
            nodes_list.append(subgraph.number_of_nodes())
            edges_list.append(subgraph.number_of_edges())
            
            # Stage B: PyG conversion + GCN Forward Inference Time
            pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id).to(device)
            
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_gcn0 = time.perf_counter()
            
            with torch.no_grad():
                out = eval_model(pyg_data.x, pyg_data.edge_index)
                prob = torch.softmax(out, dim=1)[pyg_data.central_index, 1].item()
                
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_gcn = (time.perf_counter() - t_gcn0) * 1000.0
            
            probs.append(prob)
            ctx_times.append(t_ctx)
            gcn_times.append(t_gcn)
            e2e_times.append(t_ctx + t_gcn)
            
        # Add model prediction to ACE bucket records
        if mode == "ace":
            for idx_rec, p_val in enumerate(probs):
                ace_bucket_records[idx_rec]["prob_ace"] = p_val
                ace_bucket_records[idx_rec]["pred_ace"] = int(p_val >= 0.5)

    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)
    cm = confusion_matrix(eval_y, preds, labels=[0, 1])
    
    rec = {
        "model": name,
        "training_context": ctx_label,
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
        "context_time_ms": float(np.mean(ctx_times)),
        "gcn_time_ms": float(np.mean(gcn_times)),
        "end_to_end_time_ms": float(np.mean(e2e_times)),
    }
    evaluation_records.append(rec)


# ============================================================
# MAIN COMPARISON TABLE
# ============================================================

df_eval = pd.DataFrame(evaluation_records)
df_eval.to_csv(OUTPUT_DIR / "training_ablation_metrics.csv", index=False)

print("\n" + "=" * 94)
print("MAIN COMPARISON TABLE — 5 CONTEXT-SPECIFICALLY TRAINED MODELS")
print("=" * 94)
disp_cols = ["model", "training_context", "roc_auc", "pr_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "context_time_ms", "gcn_time_ms", "end_to_end_time_ms"]
print(df_eval[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
print("=" * 94)


# ============================================================
# HOP BUCKET ANALYSIS (STEP 15)
# ============================================================

df_ace_buckets = pd.DataFrame(ace_bucket_records)
bucket_summary = []

for h_val in [1, 2, 3]:
    sub_b = df_ace_buckets[df_ace_buckets["hops"] == h_val]
    count_b = len(sub_b)
    if count_b > 0:
        illicit_pct = (sub_b["y_true"] == 1).mean() * 100.0
        avg_comp = sub_b["complexity"].mean()
        acc_b = accuracy_score(sub_b["y_true"], sub_b["pred_ace"])
        auc_b = roc_auc_score(sub_b["y_true"], sub_b["prob_ace"]) if len(np.unique(sub_b["y_true"])) > 1 else np.nan
    else:
        illicit_pct, avg_comp, acc_b, auc_b = 0.0, 0.0, 0.0, 0.0
        
    bucket_summary.append({
        "hop_bucket": f"{h_val}-Hop",
        "count": count_b,
        "pct_of_total": round((count_b / len(df_ace_buckets)) * 100, 2),
        "illicit_pct": round(illicit_pct, 2),
        "avg_complexity": round(float(avg_comp), 4),
        "accuracy": round(float(acc_b), 4),
        "roc_auc": round(float(auc_b), 4) if not np.isnan(auc_b) else None,
    })

df_bucket_summary = pd.DataFrame(bucket_summary)

print("\n" + "=" * 64)
print("ACE ROUTING BUCKET DEEP-DIVE ANALYSIS")
print("=" * 64)
print(df_bucket_summary.to_string(index=False))
print("=" * 64)


# Save summary JSON
with open(OUTPUT_DIR / "training_ablation_summary.json", "w", encoding="utf-8") as f:
    json.dump({
        "metrics": evaluation_records,
        "hop_bucket_analysis": bucket_summary,
    }, f, indent=2)


# ============================================================
# GENERATE PUBLICATION FIGURES (STEP 11)
# ============================================================

models_labels = df_eval["model"].tolist()

# Figure 1: Predictive Performance
fig, ax = plt.subplots(figsize=(8, 4.8))
x_idx = np.arange(len(models_labels))
w = 0.25
ax.bar(x_idx - w, df_eval["roc_auc"], w, label="ROC-AUC", color="#007aff")
ax.bar(x_idx, df_eval["pr_auc"], w, label="PR-AUC", color="#34c759")
ax.bar(x_idx + w, df_eval["f1"], w, label="F1 Score", color="#ff9500")

ax.set_xticks(x_idx)
ax.set_xticklabels(models_labels, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Score")
ax.set_ylim(0.70, 1.0)
ax.set_title("Figure 1: Predictive Performance (Context-Specific Training)", fontsize=11, fontweight="bold")
ax.legend(frameon=True, facecolor="white")
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fig1_predictive_performance.png", dpi=200)
plt.close(fig)

# Figure 2: Context Size
df_sub_only = df_eval[df_eval["training_context"] != "Full"].copy()
sub_labels = df_sub_only["model"].tolist()

fig, ax = plt.subplots(figsize=(7, 4.5))
x_sub = np.arange(len(sub_labels))
w_sub = 0.35
rects1 = ax.bar(x_sub - w_sub/2, df_sub_only["avg_nodes"], w_sub, label="Avg Nodes", color="#5856d6")
rects2 = ax.bar(x_sub + w_sub/2, df_sub_only["avg_edges"], w_sub, label="Avg Edges", color="#ff2d55")
ax.set_xticks(x_sub)
ax.set_xticklabels(sub_labels, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Count")
ax.set_title("Figure 2: Context Subgraph Scope per Transaction", fontsize=11, fontweight="bold")
ax.legend(frameon=True)
ax.spines[["top", "right"]].set_visible(False)
for r in rects1:
    h = r.get_height()
    ax.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
for r in rects2:
    h = r.get_height()
    ax.annotate(f"{h:.1f}", (r.get_x() + r.get_width()/2, h), xytext=(0, 3), textcoords="offset points", ha="center", fontsize=8)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fig2_context_size.png", dpi=200)
plt.close(fig)

# Figure 3: Accuracy vs Context Cost
fig, ax = plt.subplots(figsize=(6.5, 4.5))
colors = ["#1f77b4", "#ff7f0e", "#2ca02c", "#d62728", "#9467bd"]
for idx_m, row in df_sub_only.iterrows():
    ax.scatter(row["avg_nodes"], row["roc_auc"], s=140, color=colors[idx_m % len(colors)], label=row["model"], zorder=5)
    ax.annotate(row["model"], (row["avg_nodes"], row["roc_auc"]), xytext=(6, 4), textcoords="offset points", fontsize=9)
ax.set_xlabel("Average Nodes Processed per Transaction")
ax.set_ylabel("ROC-AUC")
ax.set_title("Figure 3: ROC-AUC vs. Context Node Processing Cost", fontsize=11, fontweight="bold")
ax.grid(True, linestyle="--", alpha=0.5)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fig3_accuracy_vs_context_cost.png", dpi=200)
plt.close(fig)

# Figure 4: End-to-End Latency Breakdown
fig, ax = plt.subplots(figsize=(7.5, 4.8))
x_lat = np.arange(len(sub_labels))
w_lat = 0.4
ax.bar(x_lat, df_sub_only["context_time_ms"], w_lat, label="Context Extraction (ms)", color="#ff9500")
ax.bar(x_lat, df_sub_only["gcn_time_ms"], w_lat, bottom=df_sub_only["context_time_ms"], label="GCN Inference (ms)", color="#007aff")
ax.set_xticks(x_lat)
ax.set_xticklabels(sub_labels, rotation=15, ha="right", fontsize=9)
ax.set_ylabel("Latency (ms / transaction)")
ax.set_title("Figure 4: Latency Breakdown (Extraction vs. GCN Inference)", fontsize=11, fontweight="bold")
ax.legend(frameon=True)
ax.spines[["top", "right"]].set_visible(False)
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fig4_end_to_end_latency.png", dpi=200)
plt.close(fig)

# Figure 5: ACE Hop Distribution
fig, ax = plt.subplots(figsize=(6, 4))
labels_pie = [f"{r['hop_bucket']} ({r['pct_of_total']}%)" for r in bucket_summary]
sizes = [r['count'] for r in bucket_summary]
colors_pie = ['#34c759', '#ff9500', '#ff3b30']
ax.pie(sizes, labels=labels_pie, autopct='%1.1f%%', startangle=140, colors=colors_pie, textprops=dict(fontsize=9, weight="bold"))
ax.set_title("Figure 5: ACE Hop Routing Distribution", fontsize=11, fontweight="bold")
fig.tight_layout()
fig.savefig(OUTPUT_DIR / "fig5_ace_routing_distribution.png", dpi=200)
plt.close(fig)

print(f"\nTraining campaign complete. Artifacts generated in {OUTPUT_DIR}:")
print("  - training_ablation_metrics.csv")
print("  - training_ablation_summary.json")
print("  - fig1_predictive_performance.png")
print("  - fig2_context_size.png")
print("  - fig3_accuracy_vs_context_cost.png")
print("  - fig4_end_to_end_latency.png")
print("  - fig5_ace_routing_distribution.png")
