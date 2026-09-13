"""
Training Pipeline for Phase 2 Classifier / GNN Study for ACE-GNN

Trains 13 model configurations under the strict temporal protocol:
  - Train: Timestamps 1-34
  - Validation: Timestamps 35-40
  - Test: Timestamps 41-49 (Unseen until final evaluation)

Models evaluated:
  - GCN (Fixed-1, Fixed-2, Fixed-3, ACE)
  - GraphSAGE (Fixed-1, Fixed-2, Fixed-3, ACE)
  - GAT (Fixed-1, Fixed-2, Fixed-3, ACE)
  - MLP (Target-node features only)

Checkpoints saved to: results/models/classifier_study/
"""
from pathlib import Path
import sys
import json
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
from sklearn.metrics import roc_auc_score, average_precision_score

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import GCNModel, GraphSAGEModel, GATModel, MLPModel
from src.evaluation.temporal_split import create_temporal_splits, SEED
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph
from src.ace.temporal_adaptive_context_corrected import (
    extract_corrected_adaptive_subgraph,
    load_corrected_calibration,
)

BATCH_SIZE = 256
EPOCHS = 100
TOP_K = 10

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "classifier_study"
RESULTS_DIR = PROJECT_ROOT / "results" / "classifier_study"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


def subgraph_to_pyg_with_central(subgraph, central_node, node_to_index, X_all):
    nodes = list(subgraph.nodes())
    node_to_local_idx = {node: idx for idx, node in enumerate(nodes)}

    local_indices = [node_to_index[node] for node in nodes]
    x = torch.tensor(X_all[local_indices], dtype=torch.float32)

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


def build_pyg_dataset(transactions, graph, labels, indices, mode, node_to_index, X_all, weights=None, t1=0.86, t2=0.93, hops_param=None):
    dataset = []
    t0 = time.perf_counter()
    for count, idx in enumerate(indices, 1):
        tx_id = int(transactions.iloc[idx]["txId"])

        if mode == "fixed":
            subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
        elif mode == "ace":
            subgraph, _, _ = extract_corrected_adaptive_subgraph(
                graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K
            )
        else:
            raise ValueError(f"Unknown dataset mode: {mode}")

        pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)

    return dataset


def train_gnn_model(model_cls, model_name, save_filename, train_ds, val_ds, class_weights, model_kwargs=None):
    if model_kwargs is None:
        model_kwargs = {}

    print(f"\nTraining {model_name}...", flush=True)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

    model = model_cls(input_dim=165, output_dim=2, **model_kwargs).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_auc = 0.0
    best_state_dict = None
    t0 = time.perf_counter()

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
            val_auc = float(roc_auc_score(val_y_list, val_probs))
            if val_auc >= best_val_auc:
                best_val_auc = val_auc
                best_state_dict = model.state_dict()
            avg_loss = total_loss / len(train_ds)
            print(f"  Epoch {epoch:>3d}/100 | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}", flush=True)

    train_time = time.perf_counter() - t0
    save_path = MODEL_DIR / save_filename
    torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)
    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Saved: {save_path} (Time: {train_time:.2f}s | Params: {params_count:,} | Best Val AUC: {best_val_auc:.4f})", flush=True)
    return save_path, train_time, params_count, best_val_auc


def train_mlp_model(X_all, labels, train_idx, val_idx, class_weights):
    print("\nTraining MLP (Non-Graph Control Baseline)...", flush=True)
    X_train = torch.tensor(X_all[train_idx], dtype=torch.float32)
    y_train = torch.tensor(labels[train_idx], dtype=torch.long)

    X_val = torch.tensor(X_all[val_idx], dtype=torch.float32).to(device)
    y_val = labels[val_idx]

    train_dataset = torch.utils.data.TensorDataset(X_train, y_train)
    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)

    model = MLPModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_auc = 0.0
    best_state_dict = None
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = F.cross_entropy(out, by, weight=class_weights)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(by)

        if epoch % 25 == 0 or epoch == 1 or epoch == EPOCHS:
            model.eval()
            with torch.no_grad():
                val_out = model(X_val)
                val_probs = torch.softmax(val_out, dim=1)[:, 1].cpu().numpy()
            val_auc = float(roc_auc_score(y_val, val_probs))
            if val_auc >= best_val_auc:
                best_val_auc = val_auc
                best_state_dict = model.state_dict()
            avg_loss = total_loss / len(train_idx)
            print(f"  Epoch {epoch:>3d}/100 | Loss: {avg_loss:.4f} | Val ROC-AUC: {val_auc:.4f}", flush=True)

    train_time = time.perf_counter() - t0
    save_path = MODEL_DIR / "mlp_node_only.pt"
    torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)
    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"  Saved: {save_path} (Time: {train_time:.2f}s | Params: {params_count:,} | Best Val AUC: {best_val_auc:.4f})", flush=True)
    return save_path, train_time, params_count, best_val_auc


def main():
    print("=" * 80, flush=True)
    print("PHASE 2 — CLASSIFIER / GNN STUDY TRAINING PIPELINE", flush=True)
    print("=" * 80, flush=True)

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

    weights, t1, t2 = load_corrected_calibration()

    print(f"Device                   : {device}", flush=True)
    print(f"Loaded Derived Thresholds: T1={t1:.4f}, T2={t2:.4f}", flush=True)

    # 1. Pre-build PyG datasets for all 4 context strategies (Shared across GCN, SAGE, GAT)
    context_datasets = {}
    strategies = [
        ("fixed_1hop", "fixed", 1),
        ("fixed_2hop", "fixed", 2),
        ("fixed_3hop", "fixed", 3),
        ("ace", "ace", None),
    ]

    for strat_key, mode, hops_p in strategies:
        print(f"\nBuilding PyG Datasets for Context Strategy: [{strat_key}]...", flush=True)
        t_ds0 = time.perf_counter()
        train_ds = build_pyg_dataset(
            transactions, graph, labels, train_idx, mode, node_to_index, X_all,
            weights=weights, t1=t1, t2=t2, hops_param=hops_p
        )
        val_ds = build_pyg_dataset(
            transactions, graph, labels, val_idx, mode, node_to_index, X_all,
            weights=weights, t1=t1, t2=t2, hops_param=hops_p
        )
        print(f"  [{strat_key}] Datasets built in {time.perf_counter() - t_ds0:.2f}s", flush=True)
        context_datasets[strat_key] = (train_ds, val_ds)

    training_records = []

    # 2. Train GCN Models
    gcn_configs = [
        ("GCN + Fixed-1-Hop", "gcn_fixed_1hop.pt", "fixed_1hop"),
        ("GCN + Fixed-2-Hop", "gcn_fixed_2hop.pt", "fixed_2hop"),
        ("GCN + Fixed-3-Hop", "gcn_fixed_3hop.pt", "fixed_3hop"),
        ("GCN + ACE Adaptive", "gcn_ace.pt", "ace"),
    ]
    for mname, fname, ckey in gcn_configs:
        save_path = MODEL_DIR / fname
        if save_path.exists():
            print(f"Skipping {mname} (Checkpoint already exists: {save_path.name})", flush=True)
            continue
        tr_ds, va_ds = context_datasets[ckey]
        path, t_time, params, val_auc = train_gnn_model(GCNModel, mname, fname, tr_ds, va_ds, class_weights)
        training_records.append({"model_name": mname, "filename": fname, "train_time_sec": t_time, "params": params, "val_auc": val_auc})

    # 3. Train GraphSAGE Models
    sage_configs = [
        ("GraphSAGE + Fixed-1-Hop", "sage_fixed_1hop.pt", "fixed_1hop"),
        ("GraphSAGE + Fixed-2-Hop", "sage_fixed_2hop.pt", "fixed_2hop"),
        ("GraphSAGE + Fixed-3-Hop", "sage_fixed_3hop.pt", "fixed_3hop"),
        ("GraphSAGE + ACE Adaptive", "sage_ace.pt", "ace"),
    ]
    for mname, fname, ckey in sage_configs:
        save_path = MODEL_DIR / fname
        if save_path.exists():
            print(f"Skipping {mname} (Checkpoint already exists: {save_path.name})", flush=True)
            continue
        tr_ds, va_ds = context_datasets[ckey]
        path, t_time, params, val_auc = train_gnn_model(GraphSAGEModel, mname, fname, tr_ds, va_ds, class_weights)
        training_records.append({"model_name": mname, "filename": fname, "train_time_sec": t_time, "params": params, "val_auc": val_auc})

    # 4. Train GAT Models
    gat_configs = [
        ("GAT + Fixed-1-Hop", "gat_fixed_1hop.pt", "fixed_1hop"),
        ("GAT + Fixed-2-Hop", "gat_fixed_2hop.pt", "fixed_2hop"),
        ("GAT + Fixed-3-Hop", "gat_fixed_3hop.pt", "fixed_3hop"),
        ("GAT + ACE Adaptive", "gat_ace.pt", "ace"),
    ]
    for mname, fname, ckey in gat_configs:
        save_path = MODEL_DIR / fname
        if save_path.exists():
            print(f"Skipping {mname} (Checkpoint already exists: {save_path.name})", flush=True)
            continue
        tr_ds, va_ds = context_datasets[ckey]
        path, t_time, params, val_auc = train_gnn_model(GATModel, mname, fname, tr_ds, va_ds, class_weights, model_kwargs={"hidden_dim": 16, "heads": 4})
        training_records.append({"model_name": mname, "filename": fname, "train_time_sec": t_time, "params": params, "val_auc": val_auc})

    # 5. Train MLP Model
    save_path = MODEL_DIR / "mlp_node_only.pt"
    if save_path.exists():
        print(f"Skipping MLP (Node Features Only) (Checkpoint already exists: {save_path.name})", flush=True)
    else:
        path, t_time, params, val_auc = train_mlp_model(X_all, labels, train_idx, val_idx, class_weights)
        training_records.append({"model_name": "MLP (Node Features Only)", "filename": "mlp_node_only.pt", "train_time_sec": t_time, "params": params, "val_auc": val_auc})


    # Save training records summary
    summary_path = RESULTS_DIR / "training_summary.json"
    with open(summary_path, "w", encoding="utf-8") as f:
        json.dump(training_records, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("ALL 13 CLASSIFIER STUDY CHECKPOINTS PERSISTED IN results/models/classifier_study/", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
