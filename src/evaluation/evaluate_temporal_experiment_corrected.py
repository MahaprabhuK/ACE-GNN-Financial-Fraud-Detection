"""
Corrected Full Test Set Evaluation & Multi-Stage Latency Profiling Script

Features:
  1. Causal Full-Graph Protocol: Evaluates snapshot graph G_<=t per timestamp t in [41..49].
     No future test edges from steps > t enter the evaluation graph tensor for target step t.
  2. Clear Timing Protocol:
     - Local methods: Stage A (Context Extraction), Stage B (Data Prep), Stage C (GCN), Stage D (E2E).
     - Full-Graph: Timestamp snapshot forward pass timing (explicitly documented as non-comparable).
  3. Accurate Baseline Naming:
     - Full-Graph GCN (Causal Snapshot)
     - Top-10 Degree-Truncated 1-Hop GCN
     - Top-10 Degree-Truncated 2-Hop GCN
     - Top-10 Degree-Truncated 3-Hop GCN
     - Corrected ACE Adaptive GCN (Formulation C)

Outputs saved to: results/temporal_corrected/
"""
from pathlib import Path
import sys

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

import json
import pickle
import time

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

from torch_geometric.data import Data

from src.models.gnn_model import GCNModel
from src.evaluation.temporal_split import create_temporal_splits, SEED
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph
from src.ace.temporal_adaptive_context_corrected import (
    extract_corrected_adaptive_subgraph,
    load_corrected_calibration,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "temporal_corrected"
CORRECTED_RESULTS = PROJECT_ROOT / "results" / "temporal_corrected"
CORRECTED_RESULTS.mkdir(parents=True, exist_ok=True)

TOP_K = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
feature_columns = [f"feature_{i}" for i in range(1, 166)]


def load_all_data():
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

    return transactions, graph, labels, X_all, train_idx, val_idx, test_idx, node_to_index


def extract_fixed_temporal_subgraph(graph, node_id, hops, top_k=10):
    t_step = graph.nodes[node_id].get("time_step", 49)
    nbrs = get_temporal_neighbors(graph, node_id, hops=hops, target_time_step=t_step)
    scores = {nbr: graph.degree(nbr) for nbr in nbrs}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    return extract_causal_subgraph(graph, selected, target_time_step=t_step)


def subgraph_to_pyg_with_central(subgraph, central_node, node_to_index=None, X_all=None):
    nodes = list(subgraph.nodes())
    node_to_local_idx = {node: idx for idx, node in enumerate(nodes)}

    if node_to_index is not None and X_all is not None:
        local_indices = [node_to_index[node] for node in nodes]
        x = torch.tensor(X_all[local_indices], dtype=torch.float32)
    else:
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


def run_complete_test_evaluation_corrected():
    print("=" * 80)
    print("CORRECTED FULL TEST SET EVALUATION & TIMING PROFILING PIPELINE")
    print("=" * 80)

    (
        transactions,
        graph,
        labels,
        X_all,
        train_idx,
        val_idx,
        test_idx,
        node_to_index,
    ) = load_all_data()

    weights, t1, t2 = load_corrected_calibration()
    test_df = transactions.iloc[test_idx].copy().reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()
    y_test = labels[test_idx]

    print(f"Device: {device}")
    print(f"COMPLETE Test Set Size: {len(test_tx_ids):,} labelled transactions (Steps 41..49)")

    models_specs = [
        ("Full-Graph GCN (Causal Snapshot)", "Full", MODEL_DIR / "full_graph_gcn.pt", "full", None),
        ("Top-10 Degree-Truncated 1-Hop GCN", "1-Hop", MODEL_DIR / "fixed_1hop_gcn.pt", "fixed", 1),
        ("Top-10 Degree-Truncated 2-Hop GCN", "2-Hop", MODEL_DIR / "fixed_2hop_gcn.pt", "fixed", 2),
        ("Top-10 Degree-Truncated 3-Hop GCN", "3-Hop", MODEL_DIR / "fixed_3hop_gcn.pt", "fixed", 3),
        ("Corrected ACE Adaptive GCN", "Adaptive", MODEL_DIR / "temporal_ace_gcn.pt", "ace", None),
    ]

    evaluation_records = []
    hop_distribution_payload = {}

    for name, ctx_label, ckpt_path, mode, hops_p in models_specs:
        print(f"\nEvaluating {name} on complete test set...")

        m = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
        m.eval()

        probs = []
        ctx_times, data_times, gcn_times, e2e_times = [], [], [], []
        nodes_list, edges_list = [], []
        hop_counts = {1: 0, 2: 0, 3: 0}

        if mode == "full":
            # ------------------------------------------------------------
            # CAUSAL SNAPSHOT FULL-GRAPH PROTOCOL PER TIMESTAMP t in [41..49]
            # ------------------------------------------------------------
            # For each test timestamp t:
            #   1. Extract snapshot G_<=t (all nodes with time_step <= t).
            #   2. Build PyG Data object for G_<=t (zero future edges).
            #   3. Forward pass over G_<=t.
            #   4. Predict for test target nodes at timestamp t.
            snapshot_times = []
            test_probs_dict = {}

            test_steps = sorted(test_df["time_step"].unique())

            for step in test_steps:
                # Nodes in causal snapshot G_<=step
                valid_nodes = [
                    n for n, d in graph.nodes(data=True) if d.get("time_step", 49) <= step
                ]
                valid_node_set = set(valid_nodes)
                valid_idx_map = {n: i for i, n in enumerate(valid_nodes)}

                # Build features
                valid_indices = [node_to_index[n] for n in valid_nodes]
                x_snap = torch.tensor(X_all[valid_indices], dtype=torch.float32)

                # Edges strictly within G_<=step
                src_snap, tgt_snap = [], []
                for u, v in graph.edges():
                    if u in valid_node_set and v in valid_node_set:
                        src_snap.append(valid_idx_map[u])
                        tgt_snap.append(valid_idx_map[v])

                edge_idx_snap = torch.tensor([src_snap, tgt_snap], dtype=torch.long)
                snap_pyg = Data(x=x_snap, edge_index=edge_idx_snap).to(device)

                # Time forward pass on G_<=step
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t0_snap = time.perf_counter()

                with torch.no_grad():
                    out_snap = m(snap_pyg.x, snap_pyg.edge_index)
                    probs_snap = torch.softmax(out_snap, dim=1)[:, 1].cpu().numpy()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_snap_ms = (time.perf_counter() - t0_snap) * 1000.0
                snapshot_times.append(t_snap_ms)

                # Target nodes at timestamp step
                step_target_txs = test_df[test_df["time_step"] == step]["txId"].values
                for tx_id in step_target_txs:
                    local_pos = valid_idx_map[tx_id]
                    test_probs_dict[tx_id] = probs_snap[local_pos]

            # Re-order predictions matching test_tx_ids
            probs = [test_probs_dict[tx_id] for tx_id in test_tx_ids]

            mean_snapshot_ms = float(np.mean(snapshot_times))
            per_tx_amortized_ms = (sum(snapshot_times)) / len(test_tx_ids)

            nodes_list = [graph.number_of_nodes()] * len(test_tx_ids)
            edges_list = [graph.number_of_edges()] * len(test_tx_ids)
            ctx_times = [0.0] * len(test_tx_ids)
            data_times = [0.0] * len(test_tx_ids)
            gcn_times = [per_tx_amortized_ms] * len(test_tx_ids)
            e2e_times = [per_tx_amortized_ms] * len(test_tx_ids)
            hop_str = "N/A (Full Graph Causal Snapshot)"

            print(f"  Full-Graph Causal Snapshots Profiled: {len(test_steps)} timestamps (Steps 41..49)")
            print(f"  Mean Timestamp Forward Pass Latency : {mean_snapshot_ms:.2f} ms / timestamp")
            print(f"  Batch-Amortized Latency per Target Tx: {per_tx_amortized_ms:.4f} ms / tx")

        else:
            # ------------------------------------------------------------
            # LOCAL SUBGRAPH METHOD EVALUATION & PROFILE
            # ------------------------------------------------------------
            for count, tx_id in enumerate(test_tx_ids, 1):
                # Stage A: Context Extraction Time
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()

                if mode == "fixed":
                    subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_p, top_k=TOP_K)
                    h_used = hops_p
                else:
                    subgraph, comp, h_used = extract_corrected_adaptive_subgraph(
                        graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K
                    )

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_ctx = (time.perf_counter() - t_a0) * 1000.0

                hop_counts[h_used] += 1
                nodes_list.append(subgraph.number_of_nodes())
                edges_list.append(subgraph.number_of_edges())

                # Stage B: Data Conversion Time
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_b0 = time.perf_counter()

                pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id, node_to_index=node_to_index, X_all=X_all).to(device)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_data = (time.perf_counter() - t_b0) * 1000.0

                # Stage C: GCN Inference Time
                t_c0 = time.perf_counter()

                with torch.no_grad():
                    out = m(pyg_data.x, pyg_data.edge_index)
                    prob = torch.softmax(out, dim=1)[pyg_data.central_index, 1].item()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_gcn = (time.perf_counter() - t_c0) * 1000.0

                probs.append(prob)
                ctx_times.append(t_ctx)
                data_times.append(t_data)
                gcn_times.append(t_gcn)
                e2e_times.append(t_ctx + t_data + t_gcn)

            pct1 = round((hop_counts[1] / len(test_tx_ids)) * 100.0, 1)
            pct2 = round((hop_counts[2] / len(test_tx_ids)) * 100.0, 1)
            pct3 = round((hop_counts[3] / len(test_tx_ids)) * 100.0, 1)
            hop_str = f"1H: {pct1}%, 2H: {pct2}%, 3H: {pct3}%"
            hop_distribution_payload[name] = {"counts": hop_counts, "percentages": {"1-Hop": pct1, "2-Hop": pct2, "3-Hop": pct3}}

        probs = np.array(probs)
        preds = (probs >= 0.5).astype(int)
        cm = confusion_matrix(y_test, preds, labels=[0, 1])

        rec = {
            "Method": name,
            "PR-AUC": float(average_precision_score(y_test, probs)),
            "ROC-AUC": float(roc_auc_score(y_test, probs)),
            "Precision": float(precision_score(y_test, preds, zero_division=0)),
            "Recall": float(recall_score(y_test, preds, zero_division=0)),
            "F1": float(f1_score(y_test, preds, zero_division=0)),
            "Accuracy": float(accuracy_score(y_test, preds)),
            "Average Nodes": float(np.mean(nodes_list)),
            "Average Edges": float(np.mean(edges_list)),
            "Mean Context Time": float(np.mean(ctx_times)),
            "Mean Data Time": float(np.mean(data_times)),
            "Mean GCN Time": float(np.mean(gcn_times)),
            "Mean End-to-End Time": float(np.mean(e2e_times)),
            "P95 End-to-End Time": float(np.percentile(e2e_times, 95)),
            "Hop distribution": hop_str,
            "cm_tn": int(cm[0, 0]),
            "cm_fp": int(cm[0, 1]),
            "cm_fn": int(cm[1, 0]),
            "cm_tp": int(cm[1, 1]),
        }
        evaluation_records.append(rec)

    df_eval = pd.DataFrame(evaluation_records)
    out_csv = CORRECTED_RESULTS / "temporal_ablation_metrics_corrected.csv"
    df_eval.to_csv(out_csv, index=False)

    summary_payload = {
        "evaluation_scope": "complete_test_set_corrected",
        "test_sample_size": len(test_tx_ids),
        "test_illicit_count": int((y_test == 1).sum()),
        "timing_protocol_notes": "Local methods use Stage A (context) + Stage B (prep) + Stage C (GCN). Full-graph uses Causal Per-Timestamp Snapshot forward passes over G_<=t. Batch-amortized Full Graph latency is NOT directly comparable to single-transaction local extraction.",
        "metrics": evaluation_records,
        "hop_distributions": hop_distribution_payload,
    }

    out_json = CORRECTED_RESULTS / "temporal_ablation_summary_corrected.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 90)
    print("CORRECTED EVALUATION COMPLETED. Artifacts saved:")
    print(f"  - {out_csv}")
    print(f"  - {out_json}")
    print("=" * 90)


if __name__ == "__main__":
    run_complete_test_evaluation_corrected()
