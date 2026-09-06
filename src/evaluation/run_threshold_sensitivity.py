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
)

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from torch_geometric.data import Data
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
print("ACE THRESHOLD SENSITIVITY & ROUTING ANALYSIS")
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

# Test evaluation sample (identical 1,432 test sample)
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


# ============================================================
# COMPUTE COMPLEXITY ON TRAINING DATASET (STRICT ZERO LEAKAGE)
# ============================================================

print("\nComputing complexity scores on TRAINING set transactions (zero leakage)...")
train_complexities = []
for idx in train_idx:
    tx_id = int(transactions.iloc[idx]["txId"])
    c_val = calculate_complexity(graph, tx_id)
    train_complexities.append(c_val)

train_complexities = np.array(train_complexities)
p25_train = float(np.percentile(train_complexities, 25))
p33_train = float(np.percentile(train_complexities, 33.333))
p66_train = float(np.percentile(train_complexities, 66.667))
p75_train = float(np.percentile(train_complexities, 75))

print(f"Training Complexity Quantiles:")
print(f"  25th Percentile : {p25_train:.4f}")
print(f"  33rd Percentile : {p33_train:.4f}")
print(f"  66th Percentile : {p66_train:.4f}")
print(f"  75th Percentile : {p75_train:.4f}")


# Define 5 Threshold Pairs
threshold_configs = [
    ("Current Static (0.30, 0.60)", 0.30, 0.60, "fixed_0.30_0.60"),
    ("Lower Fixed (0.15, 0.30)", 0.15, 0.30, "fixed_0.15_0.30"),
    ("Ultra-Low (0.10, 0.20)", 0.10, 0.20, "fixed_0.10_0.20"),
    (f"Train P33/P66 ({p33_train:.2f}, {p66_train:.2f})", p33_train, p66_train, "train_p33_p66"),
    (f"Train P25/P75 ({p25_train:.2f}, {p75_train:.2f})", p25_train, p75_train, "train_p25_p75"),
]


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


# Load trained ACE model checkpoint
ace_ckpt_path = MODEL_DIR / "ace_gcn.pt"
print(f"\nLoading trained ACE GCN model checkpoint: {ace_ckpt_path}")
ace_model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
ace_model.load_state_dict(torch.load(ace_ckpt_path, map_location=device))
ace_model.eval()


# ============================================================
# RUN SENSITIVITY SWEEP ACROSS THRESHOLD PAIRS
# ============================================================

print("\nExecuting threshold sensitivity sweep across 5 threshold pairs...")

results_list = []
detailed_bucket_list = []

for name, t1, t2, cfg_id in threshold_configs:
    print(f"\nEvaluating Config: {name} (T1={t1:.4f}, T2={t2:.4f})...")
    
    hop_counts = {1: 0, 2: 0, 3: 0}
    nodes_list = []
    edges_list = []
    ctx_times = []
    gcn_times = []
    e2e_times = []
    probs = []
    
    tx_detail_records = []
    
    for tx_id in eval_tx_ids:
        t_ctx0 = time.perf_counter()
        
        # Calculate complexity and assign hops
        comp = calculate_complexity(graph, tx_id)
        if comp < t1:
            h_assigned = 1
        elif comp < t2:
            h_assigned = 2
        else:
            h_assigned = 3
            
        hop_counts[h_assigned] += 1
        
        # Extract subgraph for assigned hop depth
        subgraph = extract_fixed_hop_subgraph(graph, tx_id, hops=h_assigned, top_k=TOP_K)
        t_ctx = (time.perf_counter() - t_ctx0) * 1000.0
        
        nodes_count = subgraph.number_of_nodes()
        edges_count = subgraph.number_of_edges()
        nodes_list.append(nodes_count)
        edges_list.append(edges_count)
        
        # Extract component metrics
        degree_val = graph.degree(tx_id)
        nbrs = set(graph.successors(tx_id)).union(set(graph.predecessors(tx_id)))
        if len(nbrs) > 1:
            import networkx as nx
            density_val = float(nx.density(graph.subgraph(nbrs).to_undirected()))
        else:
            density_val = 0.0
        time_step_val = float(graph.nodes[tx_id].get("time_step", 0))
        
        # PyG conversion & GCN Forward Pass
        pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id).to(device)
        
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gcn0 = time.perf_counter()
        
        with torch.no_grad():
            out = ace_model(pyg_data.x, pyg_data.edge_index)
            prob = torch.softmax(out, dim=1)[pyg_data.central_index, 1].item()
            
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gcn = (time.perf_counter() - t_gcn0) * 1000.0
        
        probs.append(prob)
        ctx_times.append(t_ctx)
        gcn_times.append(t_gcn)
        e2e_times.append(t_ctx + t_gcn)
        
        tx_detail_records.append({
            "config": name,
            "tx_id": tx_id,
            "complexity": comp,
            "assigned_hop": h_assigned,
            "degree": degree_val,
            "density": density_val,
            "time_step": time_step_val,
            "y_true": int(labels[node_to_index[tx_id]]),
            "prob": prob,
            "pred": int(prob >= 0.5),
        })

    probs = np.array(probs)
    preds = (probs >= 0.5).astype(int)
    
    total_tx = len(eval_tx_ids)
    pct_1hop = (hop_counts[1] / total_tx) * 100.0
    pct_2hop = (hop_counts[2] / total_tx) * 100.0
    pct_3hop = (hop_counts[3] / total_tx) * 100.0
    
    roc_auc = float(roc_auc_score(eval_y, probs))
    pr_auc = float(average_precision_score(eval_y, probs))
    f1 = float(f1_score(eval_y, preds, zero_division=0))
    prec = float(precision_score(eval_y, preds, zero_division=0))
    rec_val = float(recall_score(eval_y, preds, zero_division=0))
    acc = float(accuracy_score(eval_y, preds))
    
    res_row = {
        "config_name": name,
        "threshold_1": round(t1, 4),
        "threshold_2": round(t2, 4),
        "pct_1hop": round(pct_1hop, 2),
        "pct_2hop": round(pct_2hop, 2),
        "pct_3hop": round(pct_3hop, 2),
        "avg_nodes": round(float(np.mean(nodes_list)), 4),
        "avg_edges": round(float(np.mean(edges_list)), 4),
        "post_hoc_roc_auc": round(roc_auc, 4),
        "post_hoc_pr_auc": round(pr_auc, 4),
        "post_hoc_f1": round(f1, 4),
        "post_hoc_precision": round(prec, 4),
        "post_hoc_recall": round(rec_val, 4),
        "post_hoc_accuracy": round(acc, 4),
        "context_time_ms": round(float(np.mean(ctx_times)), 4),
        "gcn_time_ms": round(float(np.mean(gcn_times)), 4),
        "end_to_end_latency_ms": round(float(np.mean(e2e_times)), 4),
    }
    results_list.append(res_row)
    
    # Analyze bucket structural components
    df_details = pd.DataFrame(tx_detail_records)
    for h_val in [1, 2, 3]:
        sub_b = df_details[df_details["assigned_hop"] == h_val]
        c_b = len(sub_b)
        if c_b > 0:
            illicit_pct = (sub_b["y_true"] == 1).mean() * 100.0
            mean_comp = sub_b["complexity"].mean()
            med_comp = sub_b["complexity"].median()
            mean_deg = sub_b["degree"].mean()
            med_deg = sub_b["degree"].median()
            mean_dens = sub_b["density"].mean()
            med_dens = sub_b["density"].median()
            mean_time = sub_b["time_step"].mean()
            med_time = sub_b["time_step"].median()
            acc_b = accuracy_score(sub_b["y_true"], sub_b["pred"])
        else:
            illicit_pct, mean_comp, med_comp, mean_deg, med_deg, mean_dens, med_dens, mean_time, med_time, acc_b = 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0
            
        detailed_bucket_list.append({
            "config_name": name,
            "hop_bucket": f"{h_val}-Hop",
            "count": c_b,
            "pct_of_total": round((c_b / total_tx) * 100.0, 2),
            "illicit_pct": round(illicit_pct, 2),
            "mean_complexity": round(float(mean_comp), 4),
            "median_complexity": round(float(med_comp), 4),
            "mean_degree": round(float(mean_deg), 2),
            "median_degree": round(float(med_deg), 2),
            "mean_density": round(float(mean_dens), 4),
            "median_density": round(float(med_dens), 4),
            "mean_time_step": round(float(mean_time), 2),
            "median_time_step": round(float(med_time), 2),
            "bucket_accuracy": round(float(acc_b), 4),
        })


# ============================================================
# SAVE CSV & PRINT MAIN RESULTS TABLE
# ============================================================

df_results = pd.DataFrame(results_list)
df_results.to_csv(OUTPUT_DIR / "threshold_sensitivity.csv", index=False)

df_buckets_all = pd.DataFrame(detailed_bucket_list)
df_buckets_all.to_csv(OUTPUT_DIR / "bucket_component_analysis.csv", index=False)

print("\n" + "=" * 94)
print("MAIN THRESHOLD SENSITIVITY TABLE")
print("=" * 94)
print(df_results[["config_name", "threshold_1", "threshold_2", "pct_1hop", "pct_2hop", "pct_3hop", "avg_nodes", "post_hoc_roc_auc", "post_hoc_f1", "end_to_end_latency_ms"]].to_string(index=False))
print("=" * 94)


# ============================================================
# GENERATE VISUALIZATION FIGURE
# ============================================================

fig, axs = plt.subplots(2, 2, figsize=(11, 8))

cfg_labels = [c.split(" (")[0] for c in df_results["config_name"]]
x_pos = np.arange(len(cfg_labels))
width = 0.25

# Panel 1: Hop Distribution
axs[0, 0].bar(x_pos - width, df_results["pct_1hop"], width, label="1-Hop %", color="#34c759")
axs[0, 0].bar(x_pos, df_results["pct_2hop"], width, label="2-Hop %", color="#ff9500")
axs[0, 0].bar(x_pos + width, df_results["pct_3hop"], width, label="3-Hop %", color="#ff3b30")
axs[0, 0].set_xticks(x_pos)
axs[0, 0].set_xticklabels(cfg_labels, rotation=15, ha="right", fontsize=8)
axs[0, 0].set_ylabel("Percentage (%)")
axs[0, 0].set_title("A. Routing Hop Distribution", fontsize=10, fontweight="bold")
axs[0, 0].legend(fontsize=8)
axs[0, 0].spines[["top", "right"]].set_visible(False)

# Panel 2: Average Nodes Processed
bars = axs[0, 1].bar(x_pos, df_results["avg_nodes"], color="#5856d6", width=0.45)
axs[0, 1].axhline(8.1117, color="red", linestyle="--", label="Fixed 2-Hop (8.11)")
axs[0, 1].set_xticks(x_pos)
axs[0, 1].set_xticklabels(cfg_labels, rotation=15, ha="right", fontsize=8)
axs[0, 1].set_ylabel("Average Nodes per Tx")
axs[0, 1].set_title("B. Graph Processing Scope", fontsize=10, fontweight="bold")
axs[0, 1].legend(fontsize=8)
axs[0, 1].spines[["top", "right"]].set_visible(False)
for bar in bars:
    yval = bar.get_height()
    axs[0, 1].text(bar.get_x() + bar.get_width()/2, yval + 0.1, f"{yval:.2f}", ha='center', va='bottom', fontsize=8)

# Panel 3: Post-Hoc ROC-AUC vs Fixed Baselines
axs[1, 0].plot(x_pos, df_results["post_hoc_roc_auc"], marker="o", color="#007aff", linewidth=2, label="Post-Hoc ACE AUC")
axs[1, 0].axhline(0.9372, color="green", linestyle="--", label="Fixed 2-Hop Baseline (0.9372)")
axs[1, 0].axhline(0.9267, color="orange", linestyle=":", label="Fixed 1-Hop Baseline (0.9267)")
axs[1, 0].set_xticks(x_pos)
axs[1, 0].set_xticklabels(cfg_labels, rotation=15, ha="right", fontsize=8)
axs[1, 0].set_ylabel("ROC-AUC")
axs[1, 0].set_ylim(0.915, 0.945)
axs[1, 0].set_title("C. Post-Hoc ROC-AUC Performance", fontsize=10, fontweight="bold")
axs[1, 0].legend(fontsize=8)
axs[1, 0].spines[["top", "right"]].set_visible(False)

# Panel 4: End-to-End Latency
bars_lat = axs[1, 1].bar(x_pos, df_results["end_to_end_latency_ms"], color="#ff2d55", width=0.45)
axs[1, 1].axhline(3.5382, color="blue", linestyle="--", label="Fixed 2-Hop Latency (3.54 ms)")
axs[1, 1].set_xticks(x_pos)
axs[1, 1].set_xticklabels(cfg_labels, rotation=15, ha="right", fontsize=8)
axs[1, 1].set_ylabel("Latency (ms / transaction)")
axs[1, 1].set_title("D. End-to-End Latency Profile", fontsize=10, fontweight="bold")
axs[1, 1].legend(fontsize=8)
axs[1, 1].spines[["top", "right"]].set_visible(False)
for bar in bars_lat:
    yval = bar.get_height()
    axs[1, 1].text(bar.get_x() + bar.get_width()/2, yval + 0.05, f"{yval:.2f}", ha='center', va='bottom', fontsize=8)

fig.tight_layout()
fig.savefig(OUTPUT_DIR / "threshold_sensitivity.png", dpi=200)
plt.close(fig)

print(f"\nAnalysis complete. Figures and CSV outputs saved in {OUTPUT_DIR}.")
