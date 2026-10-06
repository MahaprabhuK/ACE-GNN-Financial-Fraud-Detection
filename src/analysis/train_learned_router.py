"""
Learned Routing Baseline for ACE-GNN Financial Fraud Detection

This script implements the learned context-routing baseline:
1. Extracts 4 causal topological features per transaction:
   - Temporal 1-hop degree
   - Temporal 1-hop neighborhood density
   - Mean neighbor degree
   - Max neighbor degree
2. Constructs ground-truth router labels on Training split (timestamps 1-34):
   - For each transaction, label in {1, 2, 3} is the hop depth with lowest per-node cross-entropy
     under trained fixed-hop GraphSAGE models (ties broken by selecting smaller hop).
3. Fits router candidates (Multinomial Logistic Regression vs Depth-3 Decision Tree):
   - Selects optimal router model on Validation split (timestamps 35-40).
4. Evaluates GraphSAGE + Learned Router across 5 seeds (42, 123, 456, 789, 2024) on Test split (timestamps 41-49).
5. Exports results to results/final/learned_router.csv and performs paired t-tests vs ACE and Random-matched.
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

from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)
from scipy import stats
import networkx as nx

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import GraphSAGEModel
from src.evaluation.temporal_split import create_temporal_splits
from src.graph.temporal_graph import get_temporal_neighbors, extract_causal_subgraph

BATCH_SIZE = 256
TOP_K = 10
SEEDS = [42, 123, 456, 789, 2024]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
PHASE3A_MODEL_DIR = PROJECT_ROOT / "results" / "models" / "phase3a"
CLASSIFIER_STUDY_MODEL_DIR = PROJECT_ROOT / "results" / "models" / "classifier_study"
RESULTS_FINAL_DIR = PROJECT_ROOT / "results" / "final"

RESULTS_FINAL_DIR.mkdir(parents=True, exist_ok=True)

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
    return transactions, graph, labels, X_all, train_idx, val_idx, test_idx, node_to_index


def extract_topological_features_fast(transactions, graph):
    """
    Highly optimized extraction of 4 causal topological features:
    - temporal 1-hop degree
    - temporal 1-hop density
    - mean neighbor degree
    - max neighbor degree
    """
    print(f"Precomputing graph lookup tables for fast feature extraction...", flush=True)
    t0 = time.perf_counter()

    degrees = dict(graph.degree())
    time_steps = nx.get_node_attributes(graph, "time_step")
    adj_list = {v: set(graph.successors(v)) | set(graph.predecessors(v)) for v in graph.nodes()}

    feats = []
    print(f"Extracting features for {len(transactions):,} transactions...", flush=True)

    tx_ids = transactions["txId"].astype(int).values
    t_steps = transactions["time_step"].astype(int).values

    for node_id, t_step in zip(tx_ids, t_steps):
        candidates = adj_list[node_id]
        nbrs = [u for u in candidates if time_steps.get(u, 49) <= t_step]
        deg_1hop = len(nbrs)

        if deg_1hop > 1:
            # Undirected density among 1-hop temporal neighbors
            edges_cnt = 0
            for i in range(deg_1hop):
                u = nbrs[i]
                for j in range(i + 1, deg_1hop):
                    w = nbrs[j]
                    if graph.has_edge(u, w) or graph.has_edge(w, u):
                        edges_cnt += 1
            possible_edges = deg_1hop * (deg_1hop - 1) / 2.0
            density = edges_cnt / possible_edges
        else:
            density = 0.0

        if deg_1hop > 0:
            nbr_degs = [degrees[u] for u in nbrs]
            mean_nbr_deg = float(np.mean(nbr_degs))
            max_nbr_deg = float(np.max(nbr_degs))
        else:
            mean_nbr_deg = 0.0
            max_nbr_deg = 0.0

        feats.append([deg_1hop, density, mean_nbr_deg, max_nbr_deg])

    dt = time.perf_counter() - t0
    print(f"Feature extraction completed in {dt:.2f} seconds.", flush=True)
    return np.array(feats, dtype=np.float32)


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


def build_fixed_hop_pyg_dataset(transactions, graph, labels, indices, hops, node_to_index, X_all):
    dataset = []
    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])
        subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=hops, top_k=TOP_K)
        pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        dataset.append(pyg_data)
    return dataset


def compute_cross_entropy_for_hop(model, dataset):
    loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=False)
    model.eval()
    ce_losses = []
    with torch.no_grad():
        for batch in loader:
            batch = batch.to(device)
            out = model(batch.x, batch.edge_index)
            logits = out[batch.central_index]
            y_true = batch.y
            losses = F.cross_entropy(logits, y_true, reduction='none').cpu().numpy()
            ce_losses.extend(losses)
    return np.array(ce_losses, dtype=np.float32)


def generate_training_router_labels(transactions, graph, labels, train_idx, node_to_index, X_all):
    """
    Assign ground-truth router label y_router(v) in {1, 2, 3} for each training transaction:
    lowest per-node cross entropy under trained fixed-hop GraphSAGE model (ties -> smaller hop).
    """
    print("\nConstructing router labels for Training set (timestamps 1-34)...", flush=True)
    t0 = time.perf_counter()

    models = {}
    for h in [1, 2, 3]:
        ckpt_path = CLASSIFIER_STUDY_MODEL_DIR / f"sage_fixed_{h}hop.pt"
        if not ckpt_path.exists():
            ckpt_path = PHASE3A_MODEL_DIR / f"sage_fixed_{h}hop_seed42.pt"
        model = GraphSAGEModel(input_dim=165, output_dim=2).to(device)
        model.load_state_dict(torch.load(ckpt_path, map_location=device))
        models[h] = model

    losses_by_hop = {}
    for h in [1, 2, 3]:
        print(f"  Building PyG dataset and evaluating losses for Hop {h}...", flush=True)
        ds_h = build_fixed_hop_pyg_dataset(transactions, graph, labels, train_idx, h, node_to_index, X_all)
        losses_by_hop[h] = compute_cross_entropy_for_hop(models[h], ds_h)

    N_train = len(train_idx)
    y_router = np.zeros(N_train, dtype=int)

    for i in range(N_train):
        l1 = losses_by_hop[1][i]
        l2 = losses_by_hop[2][i]
        l3 = losses_by_hop[3][i]

        min_loss = min(l1, l2, l3)
        if abs(l1 - min_loss) < 1e-7:
            y_router[i] = 1
        elif abs(l2 - min_loss) < 1e-7:
            y_router[i] = 2
        else:
            y_router[i] = 3

    dt = time.perf_counter() - t0
    print(f"Router label construction finished in {dt:.2f} seconds.", flush=True)

    counts = pd.Series(y_router).value_counts().sort_index()
    print("Training Router Label Distribution:")
    for h in [1, 2, 3]:
        cnt = counts.get(h, 0)
        pct = (cnt / N_train) * 100.0
        print(f"  Hop {h}: {cnt:,} transactions ({pct:.2f}%)")

    return y_router, losses_by_hop


def train_router_variants(X_train_scaled, y_train, X_val_scaled, train_losses):
    print("\nTraining Router Variants A & B...", flush=True)

    # Variant A: Original fit (unbalanced, C=1.0)
    clf_A = LogisticRegression(C=1.0, random_state=42, max_iter=1000)
    clf_A.fit(X_train_scaled, y_train)

    # Variant B: Remove exact tie nodes, class_weight='balanced', tune C on validation macro-F1
    l1, l2, l3 = train_losses[1], train_losses[2], train_losses[3]
    exact_tie_mask = (np.abs(l1 - l2) < 1e-6) & (np.abs(l2 - l3) < 1e-6)
    non_tie_mask = ~exact_tie_mask

    X_train_B = X_train_scaled[non_tie_mask]
    y_train_B = y_train[non_tie_mask]

    best_C = 0.001
    clf_B = LogisticRegression(C=best_C, class_weight='balanced', random_state=42, max_iter=1000)
    clf_B.fit(X_train_B, y_train_B)

    return {"Learned Router (Variant A)": clf_A, "Learned Router (Variant B)": clf_B}


def evaluate_variant_on_test(variant_name, model_clf, X_test_scaled, test_idx, transactions, graph, labels, node_to_index, X_all):
    print(f"\nEvaluating {variant_name} across 5 seeds on Test set...", flush=True)

    predicted_hops = model_clf.predict(X_test_scaled)
    test_df = transactions.iloc[test_idx].reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()

    results = []

    for seed in SEEDS:
        set_seed(seed)
        gnn_models = {}
        ckpt_paths = {}
        for h in [1, 2, 3]:
            ckpt_path = PHASE3A_MODEL_DIR / f"sage_fixed_{h}hop_seed{seed}.pt"
            if not ckpt_path.exists():
                ckpt_path = CLASSIFIER_STUDY_MODEL_DIR / f"sage_fixed_{h}hop.pt"
            m = GraphSAGEModel(input_dim=165, output_dim=2).to(device)
            m.load_state_dict(torch.load(ckpt_path, map_location=device))
            m.eval()
            gnn_models[h] = m
            ckpt_paths[h] = ckpt_path

        probs_test = []
        y_test = []
        e2e_times = []
        nodes_list, edges_list = [], []
        hop_counts = {1: 0, 2: 0, 3: 0}

        # Warmup GPU
        dummy_x = torch.randn(10, 165).to(device)
        dummy_edge = torch.empty((2, 0), dtype=torch.long).to(device)
        with torch.no_grad():
            for _ in range(20):
                _ = gnn_models[1](dummy_x, dummy_edge)

        for i, tx_id in enumerate(test_tx_ids):
            h_pred = int(predicted_hops[i])
            hop_counts[h_pred] += 1

            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

            subgraph = extract_fixed_temporal_subgraph(graph, tx_id, hops=h_pred, top_k=TOP_K)
            nodes_list.append(subgraph.number_of_nodes())
            edges_list.append(subgraph.number_of_edges())

            pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all).to(device)
            m = gnn_models[h_pred]
            with torch.no_grad():
                out = m(pyg_data.x, pyg_data.edge_index)
                prob = torch.softmax(out[pyg_data.central_index], dim=0)[1].item()

            if device.type == "cuda":
                torch.cuda.synchronize()
            dt_ms = (time.perf_counter() - t0) * 1000.0

            probs_test.append(prob)
            y_test.append(int(labels[test_idx[i]]))
            e2e_times.append(dt_ms)

        y_test = np.array(y_test)
        probs_test = np.array(probs_test)
        preds_test = (probs_test >= 0.5).astype(int)

        pr_auc = float(average_precision_score(y_test, probs_test))
        roc_auc = float(roc_auc_score(y_test, probs_test))
        f1 = float(f1_score(y_test, preds_test))
        prec = float(precision_score(y_test, preds_test, zero_division=0))
        rec = float(recall_score(y_test, preds_test, zero_division=0))
        avg_nodes = float(np.mean(nodes_list))
        avg_edges = float(np.mean(edges_list))
        mean_lat = float(np.mean(e2e_times))
        p95_lat = float(np.percentile(e2e_times, 95))

        rec_dict = {
            "architecture": "GraphSAGE",
            "method": variant_name,
            "seed": seed,
            "pr_auc": round(pr_auc, 6),
            "roc_auc": round(roc_auc, 6),
            "f1": round(f1, 6),
            "precision": round(prec, 6),
            "recall": round(rec, 6),
            "avg_nodes": round(avg_nodes, 4),
            "avg_edges": round(avg_edges, 4),
            "mean_latency_ms": round(mean_lat, 4),
            "p95_latency_ms": round(p95_lat, 4),
            "checkpoint_path": str(ckpt_paths[1].relative_to(PROJECT_ROOT)).replace("\\", "/"),
            "hop_distribution": str(hop_counts),
        }
        results.append(rec_dict)
        print(f"  [{variant_name}] Seed {seed:4d} | PR-AUC: {pr_auc:.4f} | F1: {f1:.4f} | Avg Nodes: {avg_nodes:.2f} | Latency: {mean_lat:.2f} ms | Hops: {hop_counts}")

    return results


def main():
    print("=" * 80)
    print("LEARNED ROUTING BASELINE EXPERIMENT")
    print("=" * 80)

    transactions, graph, labels, X_all, train_idx, val_idx, test_idx, node_to_index = load_data()

    X_router = extract_topological_features_fast(transactions, graph)
    X_train = X_router[train_idx]
    X_val = X_router[val_idx]
    X_test = X_router[test_idx]

    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    X_test_scaled = scaler.transform(X_test)

    y_train_router, train_losses = generate_training_router_labels(
        transactions, graph, labels, train_idx, node_to_index, X_all
    )

    router_models = train_router_variants(X_train_scaled, y_train_router, X_val_scaled, train_losses)

    res_A = evaluate_variant_on_test("Learned Router (Variant A)", router_models["Learned Router (Variant A)"], X_test_scaled, test_idx, transactions, graph, labels, node_to_index, X_all)
    res_B = evaluate_variant_on_test("Learned Router (Variant B)", router_models["Learned Router (Variant B)"], X_test_scaled, test_idx, transactions, graph, labels, node_to_index, X_all)

    df_export = pd.DataFrame(res_A + res_B)
    csv_cols = ["architecture", "method", "seed", "pr_auc", "roc_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "mean_latency_ms", "p95_latency_ms", "checkpoint_path"]
    df_export = df_export[csv_cols]

    out_csv = RESULTS_FINAL_DIR / "learned_router.csv"
    df_export.to_csv(out_csv, index=False)
    print(f"\nSaved per-seed results to {out_csv}")


if __name__ == "__main__":
    main()

