"""
Phase 3B — Matched Random-Routing Ablation Experiment

Compares ACE Structural Routing vs Random Hop Routing matched to ACE's exact hop probability distribution.

Purpose:
  Test whether ACE's structural complexity routing provides superior detection/efficiency trade-offs
  compared to randomly assigning 1, 2, or 3 hops according to the identical hop probability distribution.

Controls:
  - Same 9,973 test set transactions (Timestamps 41-49)
  - Same temporal causal graph (zero lookahead)
  - Same top-k=10 degree truncation
  - Matched hop probabilities (P_1 = 0.2561, P_2 = 0.3196, P_3 = 0.4243)
  - Evaluates 9 GNN configurations across 5 fixed random seeds (42, 123, 456, 789, 2024)

Exports:
  - results/phase3b/random_routing_metrics.csv
  - results/phase3b/random_routing_summary.json
  - Checkpoints: results/models/phase3b/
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

# Empirical ACE hop distribution probabilities on test set
ACE_HOP_PROBS = [0.2561, 0.3196, 0.4243]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "phase3b"
RESULTS_DIR = PROJECT_ROOT / "results" / "phase3b"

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


def extract_random_temporal_subgraph(graph, node_id, rng, probs=ACE_HOP_PROBS, top_k=10):
    """
    Extract a random temporal subgraph with hop depth sampled randomly from probs = [P(1-hop), P(2-hop), P(3-hop)].
    """
    hops = rng.choice([1, 2, 3], p=probs)
    t_step = graph.nodes[node_id].get("time_step", 49)
    nbrs = get_temporal_neighbors(graph, node_id, hops=hops, target_time_step=t_step)
    scores = {nbr: graph.degree(nbr) for nbr in nbrs}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    selected = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    subgraph = extract_causal_subgraph(graph, selected, target_time_step=t_step)
    return subgraph, hops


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


def build_random_dataset(transactions, graph, labels, indices, seed, node_to_index, X_all):
    rng = np.random.RandomState(seed)
    dataset = []
    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])
        subgraph, _ = extract_random_temporal_subgraph(graph, tx_id, rng=rng)
        pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)
    return dataset


def run_phase3b():
    print("=" * 80, flush=True)
    print("PHASE 3B — MATCHED RANDOM-ROUTING ABLATION EXPERIMENT", flush=True)
    print("=" * 80, flush=True)

    transactions, graph, labels, X_all, train_idx, val_idx, test_idx, class_weights, node_to_index = load_data()
    test_df = transactions.iloc[test_idx].copy().reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()

    print(f"Device               : {device}", flush=True)
    print(f"Target Hop Probs     : 1-Hop={ACE_HOP_PROBS[0]*100:.1f}%, 2-Hop={ACE_HOP_PROBS[1]*100:.1f}%, 3-Hop={ACE_HOP_PROBS[2]*100:.1f}%", flush=True)
    print(f"Test Set Size        : {len(test_tx_ids):,} transactions", flush=True)

    models_config = [
        ("GCN + Random Matched", GCNModel, {}, "gcn_random"),
        ("GraphSAGE + Random Matched", GraphSAGEModel, {}, "sage_random"),
        ("GAT + Random Matched", GATModel, {"hidden_dim": 16, "heads": 4}, "gat_random"),
    ]

    out_csv = RESULTS_DIR / "random_routing_metrics.csv"
    phase3b_records = []
    if out_csv.exists():
        try:
            existing_df = pd.read_csv(out_csv)
            phase3b_records = existing_df.to_dict(orient="records")
            print(f"Loaded {len(phase3b_records)} existing seed metric records from {out_csv}", flush=True)
        except Exception as e:
            print(f"Warning: Could not read existing metrics CSV ({e}). Starting fresh.", flush=True)

    evaluated_keys = {(rec["Config"], int(rec["Seed"])) for rec in phase3b_records}

    import gc

    for name, model_cls, model_kwargs, key_prefix in models_config:
        for seed in SEEDS:
            if (name, seed) in evaluated_keys:
                print(f"  [Already Evaluated] Skipping [{name}] (Seed {seed})", flush=True)
                continue

            print(f"\nBuilding Random-Routing Datasets & Training [{name}] (Seed {seed})...", flush=True)
            set_seed(seed)
            rng_test = np.random.RandomState(seed + 10000)

            # Build random datasets for train, val, and test under this seed
            train_ds = build_random_dataset(transactions, graph, labels, train_idx, seed, node_to_index, X_all)
            val_ds = build_random_dataset(transactions, graph, labels, val_idx, seed + 100, node_to_index, X_all)
            test_ds = build_random_dataset(transactions, graph, labels, test_idx, seed + 200, node_to_index, X_all)

            ckpt_filename = f"{key_prefix}_seed{seed}.pt"
            save_path = MODEL_DIR / ckpt_filename

            model = model_cls(input_dim=165, output_dim=2, **model_kwargs).to(device)

            if save_path.exists():
                print(f"  [Checkpoint Found] Preserving and loading existing checkpoint: {ckpt_filename}", flush=True)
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
                train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
                val_loader = DataLoader(val_ds, batch_size=BATCH_SIZE, shuffle=False)
                optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

                best_val_auc = 0.0
                best_state_dict = None
                t0 = time.perf_counter()

                for epoch in range(1, EPOCHS + 1):
                    model.train()
                    for batch in train_loader:
                        batch = batch.to(device)
                        optimizer.zero_grad()
                        out = model(batch.x, batch.edge_index)
                        loss = F.cross_entropy(out[batch.central_index], batch.y, weight=class_weights)
                        loss.backward()
                        optimizer.step()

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

            # Test Evaluation
            model.load_state_dict(torch.load(save_path, map_location=device))
            model.eval()

            params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
            probs_test = []
            ctx_times, data_times, infer_times, e2e_times = [], [], [], []
            nodes_list, edges_list = [], []
            hop_counts = {1: 0, 2: 0, 3: 0}

            for tx_id, pyg_data in zip(test_tx_ids, test_ds):
                t_a0 = time.perf_counter()
                subgraph, h_used = extract_random_temporal_subgraph(graph, tx_id, rng=rng_test)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_ctx = (time.perf_counter() - t_a0) * 1000.0

                hop_counts[h_used] += 1
                nodes_list.append(subgraph.number_of_nodes())
                edges_list.append(subgraph.number_of_edges())

                t_b0 = time.perf_counter()
                pyg_in = pyg_data.to(device)
                if device.type == "cuda":
                    torch.cuda.synchronize()
                t_data = (time.perf_counter() - t_b0) * 1000.0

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
                "Config": name,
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
            phase3b_records.append(rec)
            evaluated_keys.add((name, seed))

            # Save metrics incrementally
            df_metrics = pd.DataFrame(phase3b_records)
            df_metrics.to_csv(out_csv, index=False)

            print(f"  [{name} - Seed {seed}] PR-AUC: {rec['PR-AUC']:.4f} | ROC-AUC: {rec['ROC-AUC']:.4f} | Recall: {rec['Recall']:.4f} | E2E Latency: {rec['Mean E2E Latency (ms)']:.2f}ms | Hop: {hop_str}", flush=True)

            # Free memory
            del train_ds, val_ds, test_ds
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    df_metrics = pd.DataFrame(phase3b_records)
    df_metrics.to_csv(out_csv, index=False)

    metric_cols = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "Avg Nodes", "Avg Edges", "Mean E2E Latency (ms)", "P95 E2E Latency (ms)"]
    summary_dict = {}

    for name, _, _, _ in models_config:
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

    out_json = RESULTS_DIR / "random_routing_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("PHASE 3B MATCHED RANDOM-ROUTING ABLATION COMPLETED SUCCESSFULLY. Saved artifacts:", flush=True)
    print(f"  - {out_csv}", flush=True)
    print(f"  - {out_json}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    run_phase3b()
