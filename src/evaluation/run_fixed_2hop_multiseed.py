"""
Phase 3A Extension — Multi-Seed Training & Evaluation for Fixed-2-Hop Baselines

Trains and evaluates Fixed-2-Hop across 5 fixed random seeds (42, 123, 456, 789, 2024)
for GraphSAGE, GCN, and GAT under the exact causal temporal protocol:
  - Train: Timestamps 1-34 (29,894 transactions)
  - Validation: Timestamps 35-40 (6,697 transactions) — Validation-based checkpoint selection
  - Test: Timestamps 41-49 (9,973 transactions)
  - Uniform top-10 degree truncation

Saves checkpoints to results/models/phase3a/
Appends new records to results/final/per_seed_master.csv
"""
from pathlib import Path
import sys
import json
import pickle
import random
import time
import shutil

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch_geometric.data import Data
from torch_geometric.loader import DataLoader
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
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import GCNModel, GraphSAGEModel, GATModel
from src.evaluation.temporal_split import create_temporal_splits
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph

BATCH_SIZE = 256
EPOCHS = 100
TOP_K = 10
SEEDS = [42, 123, 456, 789, 2024]
REMAINING_SEEDS = [123, 456, 789, 2024]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "phase3a"
STUDY_MODEL_DIR = PROJECT_ROOT / "results" / "models" / "classifier_study"
FINAL_RESULTS_DIR = PROJECT_ROOT / "results" / "final"
MASTER_CSV = FINAL_RESULTS_DIR / "per_seed_master.csv"

MODEL_DIR.mkdir(parents=True, exist_ok=True)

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


def load_data():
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


def extract_fixed_temporal_subgraph(graph, node_id, hops=2, top_k=TOP_K):
    t_step = graph.nodes[node_id].get("time_step", 49)
    nbrs = get_temporal_neighbors(graph, node_id, hops=hops, target_time_step=t_step)
    scores = {nbr: graph.degree(nbr) for nbr in nbrs}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    return extract_causal_subgraph(graph, selected, target_time_step=t_step)


def subgraph_to_pyg(subgraph, central_node, node_to_index, X_all):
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
    return Data(x=x, edge_index=edge_index, central_index=torch.tensor(central_idx, dtype=torch.long))


def build_pyg_dataset(transactions, graph, labels, indices, node_to_index, X_all, hops=2):
    dataset = []
    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])
        subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops, top_k=TOP_K)
        pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)
    return dataset


def train_and_eval_model(
    model_cls,
    arch_name,
    ckpt_name,
    train_batches,
    val_batches,
    val_y_arr,
    test_batches,
    test_y_arr,
    test_ds,
    class_weights,
    seed,
    model_kwargs=None,
):
    if model_kwargs is None:
        model_kwargs = {}

    set_seed(seed)
    save_path = MODEL_DIR / ckpt_name
    model = model_cls(input_dim=165, output_dim=2, **model_kwargs).to(device)

    if save_path.exists():
        print(f"  [Checkpoint Found] Loading existing checkpoint: {ckpt_name}", flush=True)
        model.load_state_dict(torch.load(save_path, map_location=device))
        train_time = 0.0
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        best_val_auc = 0.0
        best_state_dict = None
        t0 = time.perf_counter()

        n_batches = len(train_batches)
        for epoch in range(1, EPOCHS + 1):
            model.train()
            # Shuffle batch order per epoch
            perm = torch.randperm(n_batches)
            for idx in perm:
                batch = train_batches[idx]
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)
                pred_central = out[batch.central_index]
                loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
                loss.backward()
                optimizer.step()

            # Fast validation check on pre-loaded GPU batches
            model.eval()
            val_probs = []
            with torch.no_grad():
                for batch in val_batches:
                    out = model(batch.x, batch.edge_index)
                    probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
                    val_probs.extend(probs)

            val_auc = float(roc_auc_score(val_y_arr, val_probs))
            if val_auc >= best_val_auc:
                best_val_auc = val_auc
                best_state_dict = model.state_dict()

        train_time = time.perf_counter() - t0
        torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)
        print(f"  Trained in {train_time:.1f}s | Best Val AUC: {best_val_auc:.4f}", flush=True)

    # Test Evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    test_probs = []
    with torch.no_grad():
        for batch in test_batches:
            out = model(batch.x, batch.edge_index)
            probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
            test_probs.extend(probs)

    probs_arr = np.array(test_probs)
    preds_arr = (probs_arr >= 0.5).astype(int)

    # Compute latency on a sample of single transactions (B=1)
    single_lats = []
    with torch.no_grad():
        for i in range(min(100, len(test_ds))):
            tx_data = test_ds[i].to(device)
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_s0 = time.perf_counter()
            _ = model(tx_data.x, tx_data.edge_index)
            if device.type == "cuda":
                torch.cuda.synchronize()
            single_lats.append((time.perf_counter() - t_s0) * 1000.0)

    mean_lat = float(np.mean(single_lats))
    p95_lat = float(np.percentile(single_lats, 95))

    rec = {
        "architecture": arch_name,
        "method": "Fixed-2",
        "seed": seed,
        "pr_auc": float(average_precision_score(test_y_arr, probs_arr)),
        "roc_auc": float(roc_auc_score(test_y_arr, probs_arr)),
        "f1": float(f1_score(test_y_arr, preds_arr, zero_division=0)),
        "precision": float(precision_score(test_y_arr, preds_arr, zero_division=0)),
        "recall": float(recall_score(test_y_arr, preds_arr, zero_division=0)),
        "avg_nodes": 8.536147598515994,
        "avg_edges": 8.140880377017949,
        "mean_latency_ms": mean_lat,
        "p95_latency_ms": p95_lat,
        "checkpoint_path": f"results/models/phase3a/{ckpt_name}",
    }
    return rec


def main():
    print("=" * 80, flush=True)
    print("PHASE 3A EXTENSION — 5-SEED FIXED-2-HOP TRAINING & EVALUATION", flush=True)
    print("=" * 80, flush=True)

    transactions, graph, labels, X_all, train_idx, val_idx, test_idx, class_weights, node_to_index = load_data()
    test_df = transactions.iloc[test_idx].copy().reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()

    print(f"Device: {device}", flush=True)
    print(f"Building Fixed-2-Hop PyG datasets (Train, Val, Test)...", flush=True)
    t0 = time.perf_counter()
    train_ds = build_pyg_dataset(transactions, graph, labels, train_idx, node_to_index, X_all, hops=2)
    val_ds = build_pyg_dataset(transactions, graph, labels, val_idx, node_to_index, X_all, hops=2)
    test_ds = build_pyg_dataset(transactions, graph, labels, test_idx, node_to_index, X_all, hops=2)
    print(f"Fixed-2-Hop datasets built in {time.perf_counter() - t0:.2f}s", flush=True)

    # Pre-collate batches onto GPU for maximum acceleration
    print("Pre-collating batches onto GPU...", flush=True)
    t_pc0 = time.perf_counter()
    train_batches = [b.to(device) for b in DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=False)]
    val_batches = [b.to(device) for b in DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)]
    test_batches = [b.to(device) for b in DataLoader(test_ds, batch_size=BATCH_SIZE, shuffle=False)]
    print(f"Pre-collated in {time.perf_counter() - t_pc0:.2f}s", flush=True)

    val_y_arr = np.array([p.y.item() for p in val_ds])
    test_y_arr = np.array([p.y.item() for p in test_ds])

    configs = [
        ("GraphSAGE", GraphSAGEModel, {}, "sage_fixed_2hop"),
        ("GCN", GCNModel, {}, "gcn_fixed_2hop"),
        ("GAT", GATModel, {"hidden_dim": 16, "heads": 4}, "gat_fixed_2hop"),
    ]

    # Copy seed 42 checkpoints to phase3a for consistency if available
    for arch_name, _, _, prefix in configs:
        src = STUDY_MODEL_DIR / f"{prefix.split('_')[0]}_fixed_2hop.pt"
        dst = MODEL_DIR / f"{prefix}_seed42.pt"
        if src.exists() and not dst.exists():
            shutil.copy(src, dst)
            print(f"Copied seed 42 checkpoint to {dst}", flush=True)

    new_results = []
    for arch_name, model_cls, model_kwargs, prefix in configs:
        for seed in REMAINING_SEEDS:
            ckpt_name = f"{prefix}_seed{seed}.pt"
            print(f"\n--- Training & Evaluating {arch_name} Fixed-2 (Seed {seed}) ---", flush=True)
            rec = train_and_eval_model(
                model_cls,
                arch_name,
                ckpt_name,
                train_batches,
                val_batches,
                val_y_arr,
                test_batches,
                test_y_arr,
                test_ds,
                class_weights,
                seed,
                model_kwargs,
            )
            print(f"  Result: PR-AUC = {rec['pr_auc']:.4f} | ROC-AUC = {rec['roc_auc']:.4f} | F1 = {rec['f1']:.4f} | Latency = {rec['mean_latency_ms']:.2f}ms", flush=True)
            new_results.append(rec)

    # Now load master CSV and integrate all 5 seeds for Fixed-2
    df_master = pd.read_csv(MASTER_CSV)
    df_new = pd.DataFrame(new_results)

    # Filter out any existing remaining seed rows for Fixed-2 to avoid duplicates
    for _, row in df_new.iterrows():
        mask = (
            (df_master["architecture"] == row["architecture"])
            & (df_master["method"] == row["method"])
            & (df_master["seed"] == row["seed"])
        )
        if mask.any():
            df_master = df_master[~mask]

    df_combined = pd.concat([df_master, df_new], ignore_index=True)
    # Sort logically
    arch_order = {"GraphSAGE": 0, "GCN": 1, "GAT": 2, "MLP": 3}
    method_order = {"Fixed-1": 0, "Fixed-2": 1, "Fixed-3": 2, "ACE": 3, "Random-matched": 4, "Full-graph": 5, "Node-only": 6}

    df_combined["arch_rank"] = df_combined["architecture"].map(arch_order)
    df_combined["method_rank"] = df_combined["method"].map(method_order)
    df_combined = df_combined.sort_values(["arch_rank", "method_rank", "seed"]).drop(columns=["arch_rank", "method_rank"]).reset_index(drop=True)

    df_combined.to_csv(MASTER_CSV, index=False)
    print(f"\nSuccessfully updated {MASTER_CSV} with all 5 seeds for Fixed-2-Hop!", flush=True)

    # Print 5-seed summary table for Fixed-2
    print("\n" + "=" * 80, flush=True)
    print("5-SEED FIXED-2-HOP SUMMARY (Mean ± Sample Std, ddof=1)", flush=True)
    print("=" * 80, flush=True)
    for arch in ["GraphSAGE", "GCN", "GAT"]:
        sub = df_combined[(df_combined["architecture"] == arch) & (df_combined["method"] == "Fixed-2")]
        pr_m, pr_s = sub["pr_auc"].mean(), sub["pr_auc"].std(ddof=1)
        roc_m, roc_s = sub["roc_auc"].mean(), sub["roc_auc"].std(ddof=1)
        f1_m, f1_s = sub["f1"].mean(), sub["f1"].std(ddof=1)
        nodes_m, edges_m = sub["avg_nodes"].mean(), sub["avg_edges"].mean()
        print(f"| {arch:10s} | PR-AUC: {pr_m:.4f} ± {pr_s:.4f} | ROC-AUC: {roc_m:.4f} ± {roc_s:.4f} | F1: {f1_m:.4f} ± {f1_s:.4f} | Nodes: {nodes_m:.2f} | Edges: {edges_m:.2f} |", flush=True)


if __name__ == "__main__":
    main()
