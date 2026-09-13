"""
Phase 6: Context-Specific Training of 5 Baseline & ACE Models Under Temporal Protocol

Models Trained:
  1. Full-Graph GCN (causal train graph)
  2. Fixed 1-Hop GCN
  3. Fixed 2-Hop GCN
  4. Fixed 3-Hop GCN
  5. ACE Adaptive GCN

All models use:
  - Same GCN architecture (GCNModel from src/models/gnn_model.py)
  - Same 165 node features
  - Same Adam optimizer (lr=0.01, weight_decay=5e-4)
  - Same 100 epochs
  - Same class-weighting cross-entropy loss
  - Same temporal split (Train time_step 1..34, Val 35..40, Test 41..49)
"""
from pathlib import Path
import json
import pickle
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score

from src.models.gnn_model import GCNModel
from src.evaluation.temporal_split import create_temporal_splits, SEED, TRAIN_MAX_STEP
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph
from src.ace.temporal_adaptive_context import (
    extract_temporal_adaptive_subgraph,
    load_calibrated_weights,
)

BATCH_SIZE = 256
EPOCHS = 100
TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "temporal"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_columns = [f"feature_{i}" for i in range(1, 166)]


def load_data_and_splits():
    transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
    with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    node_ids = list(graph.nodes())
    node_to_index = {node_id: idx for idx, node_id in enumerate(node_ids)}

    transactions = transactions[transactions["txId"].isin(node_to_index)].copy()
    transactions["node_index"] = transactions["txId"].map(node_to_index)
    transactions = transactions.sort_values("node_index").reset_index(drop=True)

    labels = transactions["label"].values.astype(np.int64)
    X_all = transactions[feature_columns].values.astype(np.float32)

    train_idx, val_idx, test_idx = create_temporal_splits(transactions)

    train_y = labels[train_idx]
    class_counts = torch.bincount(torch.tensor(train_y, dtype=torch.long), minlength=2)
    class_weights = (class_counts.sum() / (2.0 * class_counts.float())).to(device)

    return transactions, graph, labels, X_all, train_idx, val_idx, test_idx, class_weights, node_to_index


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
    data = Data(
        x=x,
        edge_index=edge_index,
        central_index=torch.tensor(central_idx, dtype=torch.long),
    )
    return data


def extract_fixed_temporal_subgraph(graph, node_id, hops, top_k=10):
    t_step = graph.nodes[node_id].get("time_step", 49)
    nbrs = get_temporal_neighbors(graph, node_id, hops=hops, target_time_step=t_step)
    scores = {nbr: graph.degree(nbr) for nbr in nbrs}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    return extract_causal_subgraph(graph, selected, target_time_step=t_step)


def build_pyg_dataset(transactions, graph, labels, indices, mode, weights=None, t1=0.08, t2=0.15, hops_param=None):
    dataset = []
    t0 = time.perf_counter()
    for count, idx in enumerate(indices, 1):
        tx_id = int(transactions.iloc[idx]["txId"])

        if mode == "fixed":
            subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
        elif mode == "ace":
            subgraph, _, _ = extract_temporal_adaptive_subgraph(
                graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K
            )
        else:
            raise ValueError(f"Unknown dataset mode: {mode}")

        pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)

        if count % 10000 == 0:
            print(f"    Building PyG subgraphs: {count:,} / {len(indices):,} ({time.perf_counter() - t0:.1f}s)", flush=True)

    return dataset


def train_subgraph_model(model_name, save_filename, train_ds, val_ds, class_weights):
    print(f"\nTraining {model_name}...", flush=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    t0 = time.perf_counter()
    best_val_auc = 0.0

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for batch in train_loader:
            batch = batch.to(device)
            optimizer.zero_grad()
            out = model(batch.x, batch.edge_index)
            pred_central = out[batch.central_index]
            loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * batch.num_graphs

        if epoch % 25 == 0 or epoch == 1 or epoch == EPOCHS:
            model.eval()
            val_probs, val_y_list = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index)
                    pred_central = out[batch.central_index]
                    probs = torch.softmax(pred_central, dim=1)[:, 1].cpu().numpy()
                    val_probs.extend(probs)
                    val_y_list.extend(batch.y.cpu().numpy())
            val_auc = roc_auc_score(val_y_list, val_probs)
            if val_auc > best_val_auc:
                best_val_auc = val_auc
            avg_loss = total_loss / len(train_ds)
            print(f"  Epoch {epoch:>3d}/100 | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}", flush=True)

    train_time = time.perf_counter() - t0
    save_path = MODEL_DIR / save_filename
    torch.save(model.state_dict(), save_path)
    print(f"  Saved: {save_path} (Training time: {train_time:.2f}s | Best Val AUC: {best_val_auc:.4f})", flush=True)
    return save_path


def main():
    print("=" * 70, flush=True)
    print("PHASE 6 — TEMPORAL CONTEXT EXPERIMENTAL MODEL TRAINING", flush=True)
    print("=" * 70, flush=True)

    (
        transactions,
        graph,
        labels,
        X_all,
        train_idx,
        val_idx,
        test_idx,
        class_weights,
        node_to_index,
    ) = load_data_and_splits()

    print(f"Device: {device}", flush=True)
    print(f"Training nodes   : {len(train_idx):,}", flush=True)
    print(f"Validation nodes : {len(val_idx):,}", flush=True)
    print(f"Test nodes       : {len(test_idx):,}", flush=True)

    weights, _ = load_calibrated_weights()
    thresh_path = RESULTS_METRICS / "ace_thresholds_temporal.json"

    if thresh_path.exists():
        with open(thresh_path, "r", encoding="utf-8") as f:
            thresh_data = json.load(f)
            t1 = thresh_data["threshold_1"]
            t2 = thresh_data["threshold_2"]
    else:
        t1, t2 = 0.0800, 0.1500

    print(f"Loaded Calibrated Weights : {weights}", flush=True)
    print(f"Loaded Derived Thresholds : T1={t1:.4f}, T2={t2:.4f}", flush=True)

    # 1. Full-Graph GCN
    print("\nTraining Model 1/5: Full-Graph GCN...", flush=True)
    train_tx_ids = set(transactions.iloc[train_idx]["txId"].values)

    source, target = [], []
    for u, v in graph.edges():
        if u in train_tx_ids and v in train_tx_ids:
            source.append(node_to_index[u])
            target.append(node_to_index[v])

    edge_index_train = torch.tensor([source, target], dtype=torch.long)
    full_pyg_data = Data(
        x=torch.tensor(X_all, dtype=torch.float32),
        edge_index=edge_index_train,
        y=torch.tensor(labels, dtype=torch.long),
    ).to(device)

    model_full = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    optimizer_full = torch.optim.Adam(model_full.parameters(), lr=0.01, weight_decay=5e-4)

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)

    t0_full = time.perf_counter()
    for epoch in range(1, EPOCHS + 1):
        model_full.train()
        optimizer_full.zero_grad()
        out = model_full(full_pyg_data.x, full_pyg_data.edge_index)
        loss = F.cross_entropy(out[train_idx_t], full_pyg_data.y[train_idx_t], weight=class_weights)
        loss.backward()
        optimizer_full.step()

        if epoch % 25 == 0 or epoch == 1 or epoch == EPOCHS:
            model_full.eval()
            with torch.no_grad():
                val_out = model_full(full_pyg_data.x, full_pyg_data.edge_index)
                val_probs = torch.softmax(val_out, dim=1)[val_idx_t, 1].cpu().numpy()
                val_auc = roc_auc_score(labels[val_idx], val_probs)
                print(f"  Epoch {epoch:>3d}/100 | Loss: {loss.item():.4f} | Val ROC-AUC: {val_auc:.4f}", flush=True)

    train_time_full = time.perf_counter() - t0_full
    torch.save(model_full.state_dict(), MODEL_DIR / "full_graph_gcn.pt")
    print(f"  Saved: {MODEL_DIR / 'full_graph_gcn.pt'} (Training time: {train_time_full:.2f}s)", flush=True)

    # 2. Subgraph Models
    subgraph_models = [
        ("Fixed 1-Hop GCN", "fixed_1hop_gcn.pt", "fixed", 1),
        ("Fixed 2-Hop GCN", "fixed_2hop_gcn.pt", "fixed", 2),
        ("Fixed 3-Hop GCN", "fixed_3hop_gcn.pt", "fixed", 3),
        ("ACE Adaptive GCN", "temporal_ace_gcn.pt", "ace", None),
    ]

    for model_name, filename, mode, hops_p in subgraph_models:
        print(f"\nBuilding PyG datasets for {model_name}...", flush=True)
        t_ds0 = time.perf_counter()
        train_ds = build_pyg_dataset(transactions, graph, labels, train_idx, mode, weights=weights, t1=t1, t2=t2, hops_param=hops_p)
        val_ds = build_pyg_dataset(transactions, graph, labels, val_idx, mode, weights=weights, t1=t1, t2=t2, hops_param=hops_p)
        print(f"Datasets built in {time.perf_counter() - t_ds0:.2f}s (Train: {len(train_ds):,}, Val: {len(val_ds):,})", flush=True)

        train_subgraph_model(model_name, filename, train_ds, val_ds, class_weights)

    print("\n" + "=" * 70, flush=True)
    print("PHASE 6 TRAINING COMPLETED SUCCESSFULLY. ALL 5 CHECKPOINTS PERSISTED.", flush=True)
    print("=" * 70, flush=True)


if __name__ == "__main__":
    main()
