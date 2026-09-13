"""
Evaluation and Latency Profiling Pipeline for Phase 2 Classifier / GNN Study

Evaluates all 13 saved checkpoints on the complete 9,973 labelled test set (Timestamps 41-49):
  1. GCN + Fixed-1, Fixed-2, Fixed-3, ACE
  2. GraphSAGE + Fixed-1, Fixed-2, Fixed-3, ACE
  3. GAT + Fixed-1, Fixed-2, Fixed-3, ACE
  4. MLP (Node Features Only)

Exports:
  - results/classifier_study/classifier_study_metrics.csv
  - results/classifier_study/classifier_study_summary.json
"""
from pathlib import Path
import sys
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

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import GCNModel, GraphSAGEModel, GATModel, MLPModel
from src.evaluation.temporal_split import create_temporal_splits, SEED
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph
from src.ace.temporal_adaptive_context_corrected import (
    extract_corrected_adaptive_subgraph,
    load_corrected_calibration,
)

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "classifier_study"
RESULTS_DIR = PROJECT_ROOT / "results" / "classifier_study"
RESULTS_DIR.mkdir(parents=True, exist_ok=True)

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


def run_classifier_study_evaluation():
    print("=" * 80, flush=True)
    print("CLASSIFIER STUDY FULL TEST SET EVALUATION & PROFILING PIPELINE", flush=True)
    print("=" * 80, flush=True)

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

    print(f"Device: {device}", flush=True)
    print(f"COMPLETE Test Set Size: {len(test_tx_ids):,} labelled transactions (Timestamps 41..49)", flush=True)

    # Load training summary records for param count and training time
    training_info = {}
    train_summary_file = RESULTS_DIR / "training_summary.json"
    if train_summary_file.exists():
        with open(train_summary_file, "r", encoding="utf-8") as f:
            t_data = json.load(f)
            for rec in t_data:
                training_info[rec["filename"]] = rec

    model_specs = [
        # GCN
        ("GCN + Fixed-1-Hop", "GCN", "gcn_fixed_1hop.pt", GCNModel, {}, "fixed", 1),
        ("GCN + Fixed-2-Hop", "GCN", "gcn_fixed_2hop.pt", GCNModel, {}, "fixed", 2),
        ("GCN + Fixed-3-Hop", "GCN", "gcn_fixed_3hop.pt", GCNModel, {}, "fixed", 3),
        ("GCN + ACE Adaptive", "GCN", "gcn_ace.pt", GCNModel, {}, "ace", None),

        # GraphSAGE
        ("GraphSAGE + Fixed-1-Hop", "GraphSAGE", "sage_fixed_1hop.pt", GraphSAGEModel, {}, "fixed", 1),
        ("GraphSAGE + Fixed-2-Hop", "GraphSAGE", "sage_fixed_2hop.pt", GraphSAGEModel, {}, "fixed", 2),
        ("GraphSAGE + Fixed-3-Hop", "GraphSAGE", "sage_fixed_3hop.pt", GraphSAGEModel, {}, "fixed", 3),
        ("GraphSAGE + ACE Adaptive", "GraphSAGE", "sage_ace.pt", GraphSAGEModel, {}, "ace", None),

        # GAT
        ("GAT + Fixed-1-Hop", "GAT", "gat_fixed_1hop.pt", GATModel, {"hidden_dim": 16, "heads": 4}, "fixed", 1),
        ("GAT + Fixed-2-Hop", "GAT", "gat_fixed_2hop.pt", GATModel, {"hidden_dim": 16, "heads": 4}, "fixed", 2),
        ("GAT + Fixed-3-Hop", "GAT", "gat_fixed_3hop.pt", GATModel, {"hidden_dim": 16, "heads": 4}, "fixed", 3),
        ("GAT + ACE Adaptive", "GAT", "gat_ace.pt", GATModel, {"hidden_dim": 16, "heads": 4}, "ace", None),

        # MLP
        ("MLP (Node Features Only)", "MLP", "mlp_node_only.pt", MLPModel, {}, "mlp", None),
    ]

    evaluation_records = []
    hop_distribution_payload = {}

    for name, family, ckpt_file, model_cls, model_kwargs, mode, hops_p in model_specs:
        print(f"\nEvaluating {name} on complete test set...", flush=True)

        m = model_cls(input_dim=165, output_dim=2, **model_kwargs).to(device)
        ckpt_path = MODEL_DIR / ckpt_file
        m.load_state_dict(torch.load(ckpt_path, map_location=device))
        m.eval()

        params_count = sum(p.numel() for p in m.parameters() if p.requires_grad)
        t_info = training_info.get(ckpt_file, {})
        train_time_sec = t_info.get("train_time_sec", 0.0)

        probs = []
        ctx_times, data_times, infer_times, e2e_times = [], [], [], []
        nodes_list, edges_list = [], []
        hop_counts = {1: 0, 2: 0, 3: 0}

        if mode == "mlp":
            # MLP Non-Graph Control Evaluation
            X_test_t = torch.tensor(X_all[test_idx], dtype=torch.float32).to(device)

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0_mlp = time.perf_counter()

            with torch.no_grad():
                out_mlp = m(X_test_t)
                probs_mlp = torch.softmax(out_mlp, dim=1)[:, 1].cpu().numpy()

            if device.type == "cuda":
                torch.cuda.synchronize()
            t_total_mlp_ms = (time.perf_counter() - t0_mlp) * 1000.0
            per_tx_mlp_ms = t_total_mlp_ms / len(test_tx_ids)

            probs = probs_mlp.tolist()
            nodes_list = [1.0] * len(test_tx_ids)
            edges_list = [0.0] * len(test_tx_ids)
            ctx_times = [0.0] * len(test_tx_ids)
            data_times = [0.0] * len(test_tx_ids)
            infer_times = [per_tx_mlp_ms] * len(test_tx_ids)
            e2e_times = [per_tx_mlp_ms] * len(test_tx_ids)
            hop_str = "N/A (MLP Node-Only)"

            print(f"  MLP Batch Evaluation Completed: {t_total_mlp_ms:.2f} ms total ({per_tx_mlp_ms:.4f} ms / tx)", flush=True)

        else:
            # GNN Local Subgraph Evaluation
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

                pyg_data = subgraph_to_pyg_with_central(subgraph, tx_id, node_to_index, X_all).to(device)

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_data = (time.perf_counter() - t_b0) * 1000.0

                # Stage C: Model Inference Time
                t_c0 = time.perf_counter()

                with torch.no_grad():
                    out = m(pyg_data.x, pyg_data.edge_index)
                    prob = torch.softmax(out, dim=1)[pyg_data.central_index, 1].item()

                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_infer = (time.perf_counter() - t_c0) * 1000.0

                probs.append(prob)
                ctx_times.append(t_ctx)
                data_times.append(t_data)
                infer_times.append(t_infer)
                e2e_times.append(t_ctx + t_data + t_infer)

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
            "Family": family,
            "Trainable Params": params_count,
            "Training Time (s)": round(train_time_sec, 2),
            "PR-AUC": float(average_precision_score(y_test, probs)),
            "ROC-AUC": float(roc_auc_score(y_test, probs)),
            "Precision": float(precision_score(y_test, preds, zero_division=0)),
            "Recall": float(recall_score(y_test, preds, zero_division=0)),
            "F1": float(f1_score(y_test, preds, zero_division=0)),
            "Accuracy": float(accuracy_score(y_test, preds)),
            "Average Nodes": float(np.mean(nodes_list)),
            "Average Edges": float(np.mean(edges_list)),
            "Mean Context Time (ms)": float(np.mean(ctx_times)),
            "Mean Data Prep Time (ms)": float(np.mean(data_times)),
            "Mean Model Infer Time (ms)": float(np.mean(infer_times)),
            "Mean E2E Latency (ms)": float(np.mean(e2e_times)),
            "P95 E2E Latency (ms)": float(np.percentile(e2e_times, 95)),
            "Hop Distribution": hop_str,
            "cm_tn": int(cm[0, 0]),
            "cm_fp": int(cm[0, 1]),
            "cm_fn": int(cm[1, 0]),
            "cm_tp": int(cm[1, 1]),
        }
        evaluation_records.append(rec)

    df_eval = pd.DataFrame(evaluation_records)
    out_csv = RESULTS_DIR / "classifier_study_metrics.csv"
    df_eval.to_csv(out_csv, index=False)

    summary_payload = {
        "study_name": "phase_2_classifier_study",
        "test_sample_size": len(test_tx_ids),
        "test_illicit_count": int((y_test == 1).sum()),
        "metrics": evaluation_records,
        "hop_distributions": hop_distribution_payload,
    }

    out_json = RESULTS_DIR / "classifier_study_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("PHASE 2 EVALUATION COMPLETED SUCCESSFULLY. Saved artifacts:", flush=True)
    print(f"  - {out_csv}", flush=True)
    print(f"  - {out_json}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_classifier_study_evaluation()
