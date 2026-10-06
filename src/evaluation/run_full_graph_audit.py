"""
Audited & Retrained Full-Graph GCN Baseline Experiment
Phase 5 — Full-Graph GCN Audit

Executes a methodologically consistent full-graph GCN baseline across 5 fixed random seeds
(42, 123, 456, 789, 2024) under strict zero-lookahead temporal controls.

Strict Protocol Alignment:
  - Temporal Split: Train (t <= 34), Validation (35 <= t <= 40), Test (41 <= t <= 49)
  - Validation Checkpoint Selection: Best validation ROC-AUC checkpoint saved per seed.
  - Test Evaluation: Single pass on held-out test transactions (Timestamps 41-49).
  - Causal Graph Snapshots: Zero future-edge lookahead.

Outputs:
  - Checkpoints: results/models/full_graph_audit/full_graph_gcn_seed{s}.pt
  - Metrics CSV: results/full_graph_audit/full_graph_metrics.csv
  - Summary JSON: results/full_graph_audit/full_graph_summary.json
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
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import GCNModel
from src.evaluation.temporal_split import create_temporal_splits, TRAIN_MAX_STEP, VAL_MAX_STEP

EPOCHS = 100
SEEDS = [42, 123, 456, 789, 2024]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "full_graph_audit"
RESULTS_DIR = PROJECT_ROOT / "results" / "full_graph_audit"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_columns = [f"feature_{i}" for i in range(1, 166)]


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


def load_data_and_build_snapshots():
    print("Loading processed transactions and transaction graph...", flush=True)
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

    # Build Causal Snapshots
    print("Building causal temporal graph snapshots for Train, Validation, and Test...", flush=True)
    
    # Node sets per snapshot
    train_tx_ids = set(transactions[transactions["time_step"] <= TRAIN_MAX_STEP]["txId"].values)
    val_tx_ids = set(transactions[transactions["time_step"] <= VAL_MAX_STEP]["txId"].values)
    test_tx_ids = set(transactions["txId"].values)

    source_tr, target_tr = [], []
    source_val, target_val = [], []
    source_test, target_test = [], []

    for u, v in graph.edges():
        u_idx = node_to_index.get(u, None)
        v_idx = node_to_index.get(v, None)
        if u_idx is None or v_idx is None:
            continue

        if u in train_tx_ids and v in train_tx_ids:
            source_tr.append(u_idx)
            target_tr.append(v_idx)

        if u in val_tx_ids and v in val_tx_ids:
            source_val.append(u_idx)
            target_val.append(v_idx)

        if u in test_tx_ids and v in test_tx_ids:
            source_test.append(u_idx)
            target_test.append(v_idx)

    train_edge_index = torch.tensor([source_tr, target_tr], dtype=torch.long)
    val_edge_index = torch.tensor([source_val, target_val], dtype=torch.long)
    test_edge_index = torch.tensor([source_test, target_test], dtype=torch.long)

    x_tensor = torch.tensor(X_all, dtype=torch.float32)
    y_tensor = torch.tensor(labels, dtype=torch.long)

    train_data = Data(x=x_tensor, edge_index=train_edge_index, y=y_tensor)
    val_data = Data(x=x_tensor, edge_index=val_edge_index, y=y_tensor)
    test_data = Data(x=x_tensor, edge_index=test_edge_index, y=y_tensor)

    print(f"  Train Causal Snapshot  (t <= 34): Nodes={train_data.num_nodes:,}, Edges={train_data.num_edges:,}", flush=True)
    print(f"  Val Causal Snapshot    (t <= 40): Nodes={val_data.num_nodes:,}, Edges={val_data.num_edges:,}", flush=True)
    print(f"  Test Causal Snapshot   (t <= 49): Nodes={test_data.num_nodes:,}, Edges={test_data.num_edges:,}", flush=True)

    return (
        transactions,
        labels,
        train_idx,
        val_idx,
        test_idx,
        class_weights,
        train_data,
        val_data,
        test_data,
    )


def train_and_eval_seed(seed, train_data, val_data, test_data, train_idx, val_idx, test_idx, labels, class_weights):
    set_seed(seed)
    save_path = MODEL_DIR / f"full_graph_gcn_seed{seed}.pt"

    train_data = train_data.to(device)
    val_data = val_data.to(device)
    test_data = test_data.to(device)

    train_idx_t = torch.tensor(train_idx, dtype=torch.long, device=device)
    val_idx_t = torch.tensor(val_idx, dtype=torch.long, device=device)
    test_idx_t = torch.tensor(test_idx, dtype=torch.long, device=device)

    model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_auc = 0.0
    best_state_dict = None
    best_epoch = 0

    t0_train = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        optimizer.zero_grad()
        out = model(train_data.x, train_data.edge_index)
        loss = F.cross_entropy(out[train_idx_t], train_data.y[train_idx_t], weight=class_weights)
        loss.backward()
        optimizer.step()

        # Validation check at each epoch
        model.eval()
        with torch.no_grad():
            val_out = model(val_data.x, val_data.edge_index)
            val_probs = torch.softmax(val_out, dim=1)[val_idx_t, 1].cpu().numpy()
            val_auc = float(roc_auc_score(labels[val_idx], val_probs))

        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            best_epoch = epoch
            best_state_dict = model.state_dict().copy()

    train_time = time.perf_counter() - t0_train
    torch.save(best_state_dict, save_path)
    print(f"  [Seed {seed}] Training completed in {train_time:.2f}s | Best Epoch: {best_epoch}/100 | Best Val ROC-AUC: {best_val_auc:.4f}", flush=True)

    # Test Evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t0_infer = time.perf_counter()

    with torch.no_grad():
        test_out = model(test_data.x, test_data.edge_index)
        test_probs = torch.softmax(test_out, dim=1)[test_idx_t, 1].cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    total_infer_time_sec = time.perf_counter() - t0_infer
    mean_per_tx_infer_ms = (total_infer_time_sec / len(test_idx)) * 1000.0

    test_y = labels[test_idx]
    preds_arr = (test_probs >= 0.5).astype(int)
    cm = confusion_matrix(test_y, preds_arr, labels=[0, 1])

    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)

    rec = {
        "Config": "Full-Graph GCN (Audited Temporal Causal)",
        "Seed": seed,
        "Trainable Params": params_count,
        "Train Time (s)": round(train_time, 2),
        "Best Epoch": best_epoch,
        "Best Val AUC": round(best_val_auc, 4),
        "PR-AUC": round(float(average_precision_score(test_y, test_probs)), 4),
        "ROC-AUC": round(float(roc_auc_score(test_y, test_probs)), 4),
        "Precision": round(float(precision_score(test_y, preds_arr, zero_division=0)), 4),
        "Recall": round(float(recall_score(test_y, preds_arr, zero_division=0)), 4),
        "F1": round(float(f1_score(test_y, preds_arr, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(test_y, preds_arr)), 4),
        "Total Test Infer Time (s)": round(total_infer_time_sec, 4),
        "Mean Per-Tx Infer Latency (ms)": round(mean_per_tx_infer_ms, 4),
        "Train Snapshot Nodes": train_data.num_nodes,
        "Train Snapshot Edges": train_data.num_edges,
        "Test Snapshot Nodes": test_data.num_nodes,
        "Test Snapshot Edges": test_data.num_edges,
        "cm_tn": int(cm[0, 0]),
        "cm_fp": int(cm[0, 1]),
        "cm_fn": int(cm[1, 0]),
        "cm_tp": int(cm[1, 1]),
    }
    return rec


def main():
    print("=" * 80, flush=True)
    print("TASK 5 — AUDITED FULL-GRAPH GCN BASELINE EVALUATION (5 SEEDS)", flush=True)
    print("=" * 80, flush=True)

    (
        transactions,
        labels,
        train_idx,
        val_idx,
        test_idx,
        class_weights,
        train_data,
        val_data,
        test_data,
    ) = load_data_and_build_snapshots()

    print(f"Device                   : {device}", flush=True)
    print(f"Train Set Size           : {len(train_idx):,} transactions", flush=True)
    print(f"Validation Set Size      : {len(val_idx):,} transactions", flush=True)
    print(f"Test Set Size            : {len(test_idx):,} transactions", flush=True)

    seed_records = []
    for seed in SEEDS:
        print(f"\nTraining & Evaluating Full-Graph GCN (Seed {seed})...", flush=True)
        rec = train_and_eval_seed(
            seed, train_data, val_data, test_data,
            train_idx, val_idx, test_idx, labels, class_weights
        )
        seed_records.append(rec)
        print(f"  [Seed {seed} Test Results] PR-AUC: {rec['PR-AUC']:.4f} | ROC-AUC: {rec['ROC-AUC']:.4f} | Recall: {rec['Recall']:.4f} | F1: {rec['F1']:.4f}", flush=True)

    out_csv = RESULTS_DIR / "full_graph_metrics.csv"
    df_metrics = pd.DataFrame(seed_records)
    df_metrics.to_csv(out_csv, index=False)

    # Compute Summary Stats (Mean +- Std)
    metric_cols = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "Train Time (s)", "Total Test Infer Time (s)", "Mean Per-Tx Infer Latency (ms)"]
    summary_dict = {"Config": "Full-Graph GCN (Audited Temporal Causal)", "Seeds": SEEDS}

    for col in metric_cols:
        vals = df_metrics[col].values
        m_val = float(np.mean(vals))
        s_val = float(np.std(vals))
        summary_dict[col] = {
            "mean": round(m_val, 4),
            "std": round(s_val, 4),
            "str": f"{m_val:.4f} ± {s_val:.4f}",
        }

    out_json = RESULTS_DIR / "full_graph_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("FULL-GRAPH GCN AUDIT EXPERIMENT COMPLETED SUCCESSFULLY.", flush=True)
    print(f"  - Metrics CSV : {out_csv}", flush=True)
    print(f"  - Summary JSON: {out_json}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
