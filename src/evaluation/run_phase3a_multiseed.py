"""
Phase 3A — Multi-Seed Robustness & ACE Threshold Repair Experiment

Trains and evaluates 9 GNN configurations across 5 fixed random seeds (42, 123, 456, 789, 2024):
  - GCN (Fixed-1, Fixed-3, ACE)
  - GraphSAGE (Fixed-1, Fixed-3, ACE)
  - GAT (Fixed-1, Fixed-3, ACE)

Strict Protocol:
  - Train: Timestamps 1-34
  - Validation: Timestamps 35-40 (Best epoch model selection)
  - Test: Timestamps 41-49 (9,973 transactions)

Exports:
  - results/phase3a/multiseed_metrics.csv
  - results/phase3a/multiseed_summary.json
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
from src.ace.temporal_adaptive_context_corrected import (
    extract_corrected_adaptive_subgraph,
    load_corrected_calibration,
)

BATCH_SIZE = 256
EPOCHS = 100
TOP_K = 10
SEEDS = [42, 123, 456, 789, 2024]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "phase3a"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase3a"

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


def extract_fixed_temporal_subgraph(graph, node_id, hops, top_k=10):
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


def build_pyg_dataset(transactions, graph, labels, indices, mode, node_to_index, X_all, weights=None, t1=0.86, t2=0.93, hops_param=None):
    dataset = []
    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])
        if mode == "fixed":
            subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
        elif mode == "ace":
            subgraph, _, _ = extract_corrected_adaptive_subgraph(graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K)
        else:
            raise ValueError(f"Unknown mode: {mode}")

        pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)
    return dataset


def train_and_eval_model(model_cls, model_name, ckpt_name, train_ds, val_ds, test_ds, test_tx_ids, graph, weights, t1, t2, class_weights, seed, mode, hops_param, model_kwargs=None):
    if model_kwargs is None:
        model_kwargs = {}

    set_seed(seed)
    save_path = MODEL_DIR / ckpt_name
    model = model_cls(input_dim=165, output_dim=2, **model_kwargs).to(device)

    if save_path.exists():
        print(f"  [Checkpoint Found] Preserving and loading existing checkpoint: {ckpt_name}", flush=True)
        model.load_state_dict(torch.load(save_path, map_location=device))
        train_time = 0.0
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
        model.eval()
        val_probs, val_y = [], []
        with torch.no_grad():
            for batch in val_loader:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index)
                probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
                val_probs.extend(probs)
                val_y.extend(batch.y.cpu().numpy())
        best_val_auc = float(roc_auc_score(val_y, val_probs))
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
        train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
        val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)

        best_val_auc = 0.0
        best_state_dict = None
        t0 = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for batch in train_loader:
                batch = batch.to(device)
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)
                pred_central = out[batch.central_index]
                loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
                loss.backward()
                optimizer.step()

            # Validation check
            model.eval()
            val_probs, val_y = [], []
            with torch.no_grad():
                for batch in val_loader:
                    batch = batch.to(device)
                    out = model(batch.x, batch.edge_index)
                    probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
                    val_probs.extend(probs)
                    val_y.extend(batch.y.cpu().numpy())

            val_auc = float(roc_auc_score(val_y, val_probs))
            if val_auc >= best_val_auc:
                best_val_auc = val_auc
                best_state_dict = model.state_dict()

        train_time = time.perf_counter() - t0
        torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)

    # 2. Test Evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    probs_test = []
    ctx_times, data_times, infer_times, e2e_times = [], [], [], []
    nodes_list, edges_list = [], []
    hop_counts = {1: 0, 2: 0, 3: 0}

    for tx_id, pyg_data in zip(test_tx_ids, test_ds):
        # Stage A: Context
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_a0 = time.perf_counter()

        if mode == "fixed":
            subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops_param, top_k=TOP_K)
            h_used = hops_param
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

        # Stage B: Data Prep
        t_b0 = time.perf_counter()
        pyg_in = pyg_data.to(device)
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_data = (time.perf_counter() - t_b0) * 1000.0

        # Stage C: Model Inference
        t_c0 = time.perf_counter()
        with torch.no_grad():
            out = model(pyg_in.x, pyg_in.edge_index)
            prob = torch.softmax(out, dim=1)[pyg_in.central_index, 1].item()
        if device.type == "cuda":
            torch.cuda.synchronize()
        t_infer = (time.perf_counter() - t_c0) * 1000.0

        probs_test.append(prob)
        ctx_times.append(t_ctx)
        data_times.append(t_data)
        infer_times.append(t_infer)
        e2e_times.append(t_ctx + t_data + t_infer)

    test_y = np.array([p.y.item() for p in test_ds])
    probs_arr = np.array(probs_test)
    preds_arr = (probs_arr >= 0.5).astype(int)
    cm = confusion_matrix(test_y, preds_arr, labels=[0, 1])

    pct1 = round((hop_counts[1] / len(test_tx_ids)) * 100.0, 1)
    pct2 = round((hop_counts[2] / len(test_tx_ids)) * 100.0, 1)
    pct3 = round((hop_counts[3] / len(test_tx_ids)) * 100.0, 1)
    hop_str = f"1H: {pct1}%, 2H: {pct2}%, 3H: {pct3}%"

    rec = {
        "Config": model_name,
        "Seed": seed,
        "Trainable Params": params_count,
        "Train Time (s)": round(train_time, 2),
        "Best Val AUC": best_val_auc,
        "PR-AUC": float(average_precision_score(test_y, probs_arr)),
        "ROC-AUC": float(roc_auc_score(test_y, probs_arr)),
        "Precision": float(precision_score(test_y, preds_arr, zero_division=0)),
        "Recall": float(recall_score(test_y, preds_arr, zero_division=0)),
        "F1": float(f1_score(test_y, preds_arr, zero_division=0)),
        "Accuracy": float(accuracy_score(test_y, preds_arr)),
        "Avg Nodes": float(np.mean(nodes_list)),
        "Avg Edges": float(np.mean(edges_list)),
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
    return rec


def main():
    print("=" * 80, flush=True)
    print("PHASE 3A — MULTI-SEED ROBUSTNESS EXPERIMENT (5 SEEDS x 9 CONFIGS)", flush=True)
    print("=" * 80, flush=True)

    transactions, graph, labels, X_all, train_idx, val_idx, test_idx, class_weights, node_to_index = load_data()
    weights, t1, t2 = load_corrected_calibration()
    test_df = transactions.iloc[test_idx].copy().reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()

    print(f"Device                   : {device}", flush=True)
    print(f"Loaded Derived Thresholds: T1={t1:.4f}, T2={t2:.4f}", flush=True)
    print(f"Test Set Size            : {len(test_tx_ids):,} transactions", flush=True)

    configs = [
        # GCN
        ("GCN + Fixed-1-Hop", GCNModel, {}, "fixed", 1, "gcn_fixed_1hop"),
        ("GCN + Fixed-3-Hop", GCNModel, {}, "fixed", 3, "gcn_fixed_3hop"),
        ("GCN + ACE Adaptive", GCNModel, {}, "ace", None, "gcn_ace"),

        # GraphSAGE
        ("GraphSAGE + Fixed-1-Hop", GraphSAGEModel, {}, "fixed", 1, "sage_fixed_1hop"),
        ("GraphSAGE + Fixed-3-Hop", GraphSAGEModel, {}, "fixed", 3, "sage_fixed_3hop"),
        ("GraphSAGE + ACE Adaptive", GraphSAGEModel, {}, "ace", None, "sage_ace"),

        # GAT
        ("GAT + Fixed-1-Hop", GATModel, {"hidden_dim": 16, "heads": 4}, "fixed", 1, "gat_fixed_1hop"),
        ("GAT + Fixed-3-Hop", GATModel, {"hidden_dim": 16, "heads": 4}, "fixed", 3, "gat_fixed_3hop"),
        ("GAT + ACE Adaptive", GATModel, {"hidden_dim": 16, "heads": 4}, "ace", None, "gat_ace"),
    ]

    out_csv = RESULTS_DIR / "multiseed_metrics.csv"
    all_seed_records = []
    if out_csv.exists():
        try:
            existing_df = pd.read_csv(out_csv)
            all_seed_records = existing_df.to_dict(orient="records")
            print(f"Loaded {len(all_seed_records)} existing seed metric records from {out_csv}", flush=True)
        except Exception as e:
            print(f"Warning: Could not read existing metrics CSV ({e}). Starting fresh.", flush=True)

    evaluated_keys = {(rec["Config"], int(rec["Seed"])) for rec in all_seed_records}

    # Group configs by context strategy to build PyG datasets lazily
    strategy_groups = [
        ("fixed_1", "fixed", 1, [c for c in configs if c[3] == "fixed" and c[4] == 1]),
        ("fixed_3", "fixed", 3, [c for c in configs if c[3] == "fixed" and c[4] == 3]),
        ("ace", "ace", None, [c for c in configs if c[3] == "ace"]),
    ]

    import gc

    for ckey, mode, hops_p, group_configs in strategy_groups:
        # Check if all configs in this strategy group are already evaluated
        needs_build = False
        for name, _, _, _, _, key_prefix in group_configs:
            for seed in SEEDS:
                if (name, seed) not in evaluated_keys:
                    needs_build = True
                    break
            if needs_build:
                break

        if not needs_build:
            print(f"\nSkipping dataset build for Context Strategy [{ckey}] (all configs already evaluated).", flush=True)
            continue

        print(f"\nBuilding PyG Datasets for Context Strategy [{ckey}]...", flush=True)
        t_ds0 = time.perf_counter()
        tr_ds = build_pyg_dataset(transactions, graph, labels, train_idx, mode, node_to_index, X_all, weights, t1, t2, hops_p)
        va_ds = build_pyg_dataset(transactions, graph, labels, val_idx, mode, node_to_index, X_all, weights, t1, t2, hops_p)
        te_ds = build_pyg_dataset(transactions, graph, labels, test_idx, mode, node_to_index, X_all, weights, t1, t2, hops_p)
        print(f"  Built strategy [{ckey}] in {time.perf_counter() - t_ds0:.2f}s", flush=True)

        for name, model_cls, model_kwargs, m_mode, m_hops, key_prefix in group_configs:
            for seed in SEEDS:
                if (name, seed) in evaluated_keys:
                    print(f"  [Already Evaluated] Skipping [{name}] (Seed {seed})", flush=True)
                    continue

                ckpt_name = f"{key_prefix}_seed{seed}.pt"
                print(f"\nTraining & Evaluating [{name}] (Seed {seed})...", flush=True)
                rec = train_and_eval_model(
                    model_cls, name, ckpt_name, tr_ds, va_ds, te_ds, test_tx_ids,
                    graph, weights, t1, t2, class_weights, seed, m_mode, m_hops, model_kwargs
                )
                all_seed_records.append(rec)
                evaluated_keys.add((name, seed))

                # Save metrics incrementally
                df_metrics = pd.DataFrame(all_seed_records)
                df_metrics.to_csv(out_csv, index=False)

                print(f"  [Seed {seed}] PR-AUC: {rec['PR-AUC']:.4f} | ROC-AUC: {rec['ROC-AUC']:.4f} | Recall: {rec['Recall']:.4f} | E2E Latency: {rec['Mean E2E Latency (ms)']:.2f}ms | Hop: {rec['Hop Distribution']}", flush=True)

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

        # Free memory before next strategy group
        del tr_ds, va_ds, te_ds
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    # Final Summary Export
    df_metrics = pd.DataFrame(all_seed_records)
    df_metrics.to_csv(out_csv, index=False)

    # Compute Mean +- Std aggregation per config
    metric_cols = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "Avg Nodes", "Avg Edges", "Mean E2E Latency (ms)", "P95 E2E Latency (ms)"]
    summary_dict = {}

    for name, _, _, _, _, _ in configs:
        sub = df_metrics[df_metrics["Config"] == name]
        summary_dict[name] = {}
        for col in metric_cols:
            vals = sub[col].values
            m_val = float(np.mean(vals))
            s_val = float(np.std(vals))
            summary_dict[name][col] = {
                "mean": round(m_val, 4),
                "std": round(s_val, 4),
                "str": f"{m_val:.4f} ± {s_val:.4f}",
            }
        summary_dict[name]["Hop Distribution"] = sub["Hop Distribution"].iloc[0]

    out_json = RESULTS_DIR / "multiseed_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("PHASE 3A MULTI-SEED EXPERIMENT COMPLETED SUCCESSFULLY. Saved artifacts:", flush=True)
    print(f"  - {out_csv}", flush=True)
    print(f"  - {out_json}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
