"""
Phases 7, 8, 10: Full Test Set Evaluation & Multi-Stage Latency Profiling

Evaluates all 5 context-specifically trained GCN checkpoints on the COMPLETE Test Set (9,973 transactions).

Multi-Stage Latency Breakdown:
  Stage A (Context Extraction): Complexity calculation, BFS, degree ranking, top-k selection, subgraph creation.
  Stage B (Data Conversion): NetworkX -> PyG Data, tensor construction, device transfer.
  Stage C (GCN Inference): PyG forward pass, softmax.
  Stage D (End-to-End): Stage A + Stage B + Stage C.
"""
from pathlib import Path
import json
import pickle
import random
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
from src.ace.temporal_adaptive_context import (
    extract_temporal_adaptive_subgraph,
    load_calibrated_weights,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "temporal"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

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


def run_complete_test_evaluation():
    print("=" * 75)
    print("PHASES 7, 8 & 10 — COMPLETE TEST SET EVALUATION & LATENCY PROFILING")
    print("=" * 75)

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

    weights, _ = load_calibrated_weights()
    thresh_path = RESULTS_METRICS / "ace_thresholds_temporal.json"
    if thresh_path.exists():
        with open(thresh_path, "r", encoding="utf-8") as f:
            thresh_data = json.load(f)
            t1 = thresh_data["threshold_1"]
            t2 = thresh_data["threshold_2"]
    else:
        t1, t2 = 0.0800, 0.1500

    test_tx_ids = transactions.iloc[test_idx]["txId"].astype(int).tolist()
    y_test = labels[test_idx]

    print(f"Device: {device}")
    print(f"COMPLETE Test Set Size: {len(test_tx_ids):,} labelled transactions (Steps 41..49)")
    print(f"Test Class Distribution: Licit={(y_test == 0).sum():,}, Illicit={(y_test == 1).sum():,}")

    models_specs = [
        ("Full Graph", "Full", MODEL_DIR / "full_graph_gcn.pt", "full", None),
        ("Fixed 1-Hop", "1-Hop", MODEL_DIR / "fixed_1hop_gcn.pt", "fixed", 1),
        ("Fixed 2-Hop", "2-Hop", MODEL_DIR / "fixed_2hop_gcn.pt", "fixed", 2),
        ("Fixed 3-Hop", "3-Hop", MODEL_DIR / "fixed_3hop_gcn.pt", "fixed", 3),
        ("ACE", "Adaptive", MODEL_DIR / "temporal_ace_gcn.pt", "ace", None),
    ]

    evaluation_records = []
    hop_distribution_payload = {}

    # Build full causal test graph tensor for Full-Graph GCN baseline
    train_val_tx_ids = set(transactions.iloc[np.concatenate([train_idx, val_idx])]["txId"].values)
    causal_test_tx_ids = train_val_tx_ids.union(set(test_tx_ids))

    source_causal, target_causal = [], []
    for u, v in graph.edges():
        if u in causal_test_tx_ids and v in causal_test_tx_ids:
            source_causal.append(node_to_index[u])
            target_causal.append(node_to_index[v])

    edge_index_causal = torch.tensor([source_causal, target_causal], dtype=torch.long)
    full_test_pyg = Data(
        x=torch.tensor(X_all, dtype=torch.float32),
        edge_index=edge_index_causal,
    ).to(device)

    for name, ctx_label, ckpt_path, mode, hops_p in models_specs:
        print(f"\nEvaluating {name} on complete test set...")

        m = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
        m.eval()

        probs = []
        ctx_times = []
        data_times = []
        gcn_times = []
        e2e_times = []
        nodes_list = []
        edges_list = []
        hop_counts = {1: 0, 2: 0, 3: 0}

        if mode == "full":
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            with torch.no_grad():
                out_full = m(full_test_pyg.x, full_test_pyg.edge_index)
                probs_all = torch.softmax(out_full, dim=1)[:, 1].cpu().numpy()

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_full_inf = (time.perf_counter() - t0) * 1000.0

            probs = probs_all[test_idx]
            per_tx_gcn_ms = t_full_inf / len(test_tx_ids)

            nodes_list = [graph.number_of_nodes()] * len(test_tx_ids)
            edges_list = [graph.number_of_edges()] * len(test_tx_ids)
            ctx_times = [0.0] * len(test_tx_ids)
            data_times = [0.0] * len(test_tx_ids)
            gcn_times = [per_tx_gcn_ms] * len(test_tx_ids)
            e2e_times = [per_tx_gcn_ms] * len(test_tx_ids)
            hop_str = "N/A (Full Graph)"

        else:
            for count, tx_id in enumerate(test_tx_ids, 1):
                # Stage A: Context Extraction Time
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_a0 = time.perf_counter()

                if mode == "fixed":
                    subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_p, top_k=TOP_K)
                    h_used = hops_p
                else:
                    subgraph, comp, h_used = extract_temporal_adaptive_subgraph(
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

                pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id).to(device)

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

                if count % 2500 == 0:
                    print(f"  Processed {count:,} / {len(test_tx_ids):,} test nodes...")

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
    df_eval.to_csv(RESULTS_METRICS / "temporal_ablation_metrics.csv", index=False)

    summary_payload = {
        "evaluation_scope": "complete_test_set",
        "test_sample_size": len(test_tx_ids),
        "test_illicit_count": int((y_test == 1).sum()),
        "metrics": evaluation_records,
        "hop_distributions": hop_distribution_payload,
    }

    with open(RESULTS_METRICS / "temporal_ablation_summary.json", "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 90)
    print("FINAL TEMPORAL EXPERIMENT RESULTS TABLE (COMPLETE TEST SET)")
    print("=" * 90)
    disp_cols = [
        "Method",
        "PR-AUC",
        "ROC-AUC",
        "Precision",
        "Recall",
        "F1",
        "Average Nodes",
        "Average Edges",
        "Mean Context Time",
        "Mean GCN Time",
        "Mean End-to-End Time",
        "P95 End-to-End Time",
        "Hop distribution",
    ]
    print(df_eval[disp_cols].to_string(index=False, float_format=lambda v: f"{v:.4f}"))
    print("=" * 90)

    print(f"\nArtifacts saved:")
    print(f"  - {RESULTS_METRICS / 'temporal_ablation_metrics.csv'}")
    print(f"  - {RESULTS_METRICS / 'temporal_ablation_summary.json'}")


if __name__ == "__main__":
    run_complete_test_evaluation()
