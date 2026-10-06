"""
ACE Weight Sensitivity Experiment
Phase 6 — Weight Sensitivity Sweep across (w_deg, w_dens)

Evaluates 4 weight pairs:
  1. (0.50, 0.50)
  2. (0.60, 0.40)
  3. (0.70, 0.30) - Baseline Configuration
  4. (0.80, 0.20)

Methodological Protocol:
  - Thresholds T1 (P40) and T2 (P70) are recomputed INDEPENDENTLY for each weight pair
    using ONLY training-period transactions (time_step <= 34).
  - Evaluated across 5 fixed random seeds (42, 123, 456, 789, 2024).
  - Evaluated on GraphSAGE and GCN backbones under strict temporal protocol.
  - Model checkpoints selected based on peak validation ROC-AUC (Timestamps 35-40).
  - Held-out test evaluation on Timestamps 41-49.

Outputs:
  - Checkpoints: results/models/weight_sensitivity/
  - Metrics CSV: results/weight_sensitivity/weight_sensitivity_metrics.csv
  - Thresholds CSV: results/weight_sensitivity/weight_sensitivity_thresholds.csv
  - Summary JSON: results/weight_sensitivity/weight_sensitivity_summary.json
"""
from pathlib import Path
import sys
import json
import pickle
import random
import time
import gc

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from torch_geometric.data import Data, Batch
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

from src.models.classifier_models import GCNModel, GraphSAGEModel
from src.evaluation.temporal_split import create_temporal_splits, TRAIN_MAX_STEP, VAL_MAX_STEP
from src.graph.temporal_graph import extract_causal_subgraph, get_temporal_neighbors
from src.ace.temporal_adaptive_context_corrected import calculate_corrected_complexity, select_hops_threshold

EPOCHS = 100
BATCH_SIZE = 256
TOP_K = 10
SEEDS = [42, 123, 456, 789, 2024]
WEIGHT_PAIRS = [
    (0.50, 0.50),
    (0.60, 0.40),
    (0.70, 0.30),
    (0.80, 0.20),
]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "weight_sensitivity"
RESULTS_DIR = PROJECT_ROOT / "results" / "weight_sensitivity"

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


def calibrate_weight_pair(graph, transactions, train_idx, w_deg, w_dens):
    train_df = transactions.iloc[train_idx].copy().reset_index(drop=True)
    weights_dict = {"degree_deficit": w_deg, "density_deficit": w_dens}

    train_comps = []
    for _, row in train_df.iterrows():
        tx_id = int(row["txId"])
        t_step = int(row["time_step"])
        comp = calculate_corrected_complexity(
            graph, tx_id, weights=weights_dict, max_time_step=t_step
        )
        train_comps.append(comp)

    train_comps = np.array(train_comps, dtype=float)
    t1 = float(np.percentile(train_comps, 40))
    t2 = float(np.percentile(train_comps, 70))

    h1_cnt = int((train_comps < t1).sum())
    h2_cnt = int(((train_comps >= t1) & (train_comps < t2)).sum())
    h3_cnt = int((train_comps >= t2).sum())
    total_tr = len(train_comps)

    calib_record = {
        "w_degree": w_deg,
        "w_density": w_dens,
        "P40_Threshold_T1": round(t1, 4),
        "P70_Threshold_T2": round(t2, 4),
        "Exact_P40": t1,
        "Exact_P70": t2,
        "Train_1Hop_Pct": round(h1_cnt / total_tr * 100.0, 2),
        "Train_2Hop_Pct": round(h2_cnt / total_tr * 100.0, 2),
        "Train_3Hop_Pct": round(h3_cnt / total_tr * 100.0, 2),
    }
    return weights_dict, t1, t2, calib_record


def extract_custom_adaptive_subgraph(graph, node_id, weights_dict, t1, t2, top_k=10):
    node_data = graph.nodes[node_id]
    target_time_step = node_data.get("time_step", 49)

    complexity = calculate_corrected_complexity(
        graph, node_id, weights=weights_dict, max_time_step=target_time_step
    )
    hops = select_hops_threshold(complexity, t1=t1, t2=t2)

    neighbors = get_temporal_neighbors(
        graph, node_id, hops=hops, target_time_step=target_time_step
    )

    scores = {nbr: graph.degree(nbr) for nbr in neighbors}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    selected_nodes = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    subgraph = extract_causal_subgraph(
        graph, selected_nodes, target_time_step=target_time_step
    )

    return subgraph, complexity, hops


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


def build_pyg_dataset_and_prebatch(transactions, graph, labels, indices, node_to_index, X_all, weights_dict, t1, t2, is_test=False):
    data_list = []
    meta_info = []

    for idx in indices:
        tx_id = int(transactions.iloc[idx]["txId"])

        if is_test:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.perf_counter()

        subgraph, _, h_used = extract_custom_adaptive_subgraph(
            graph, tx_id, weights_dict, t1, t2, top_k=TOP_K
        )

        if is_test:
            if device.type == "cuda":
                torch.cuda.synchronize()
            t_ctx = (time.perf_counter() - t0) * 1000.0

        pyg_data = subgraph_to_pyg(subgraph, tx_id, node_to_index, X_all)
        pyg_data.y = torch.tensor([int(labels[idx])], dtype=torch.long)
        data_list.append(pyg_data)

        if is_test:
            meta_info.append({
                "nodes": subgraph.number_of_nodes(),
                "edges": subgraph.number_of_edges(),
                "hop": h_used,
                "context_time_ms": t_ctx,
            })

    # Pre-batch data list into PyG Batch objects
    batched_list = [
        Batch.from_data_list(data_list[i : i + BATCH_SIZE])
        for i in range(0, len(data_list), BATCH_SIZE)
    ]

    if is_test:
        return batched_list, data_list, meta_info
    return batched_list


def train_and_eval_model(model_cls, backbone_name, config_name, ckpt_name, train_batches, val_batches, test_ds, test_meta, weights_dict, t1, t2, class_weights, seed):
    set_seed(seed)
    save_path = MODEL_DIR / ckpt_name
    model = model_cls(input_dim=165, output_dim=2).to(device)

    if save_path.exists():
        print(f"  [Checkpoint Found] Loading existing checkpoint: {ckpt_name}", flush=True)
        model.load_state_dict(torch.load(save_path, map_location=device))
        train_time = 0.0
        model.eval()
        val_probs, val_y = [], []
        with torch.no_grad():
            for batch in val_batches:
                batch = batch.to(device)
                out = model(batch.x, batch.edge_index)
                probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
                val_probs.extend(probs)
                val_y.extend(batch.y.cpu().numpy())
        best_val_auc = float(roc_auc_score(val_y, val_probs))
        best_epoch = 0
    else:
        optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

        # Pre-move batched data list to GPU RAM if GPU available for extreme speed
        gpu_train_batches = [b.to(device) for b in train_batches]
        gpu_val_batches = [b.to(device) for b in val_batches]

        best_val_auc = 0.0
        best_state_dict = None
        best_epoch = 0
        t0 = time.perf_counter()

        for epoch in range(1, EPOCHS + 1):
            model.train()
            for batch in gpu_train_batches:
                optimizer.zero_grad()
                out = model(batch.x, batch.edge_index)
                pred_central = out[batch.central_index]
                loss = F.cross_entropy(pred_central, batch.y, weight=class_weights)
                loss.backward()
                optimizer.step()

            # Validation evaluation (every 5 epochs)
            if epoch % 5 == 0 or epoch == 1 or epoch == EPOCHS:
                model.eval()
                val_probs, val_y = [], []
                with torch.no_grad():
                    for batch in gpu_val_batches:
                        out = model(batch.x, batch.edge_index)
                        probs = torch.softmax(out[batch.central_index], dim=1)[:, 1].cpu().numpy()
                        val_probs.extend(probs)
                        val_y.extend(batch.y.cpu().numpy())

                val_auc = float(roc_auc_score(val_y, val_probs))
                if val_auc >= best_val_auc:
                    best_val_auc = val_auc
                    best_epoch = epoch
                    best_state_dict = model.state_dict().copy()

        train_time = time.perf_counter() - t0
        torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)
        del gpu_train_batches, gpu_val_batches

    # Fast Test Evaluation using pre-extracted PyG objects and meta-info
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    params_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
    probs_test = []
    ctx_times, data_times, infer_times, e2e_times = [], [], [], []
    nodes_list, edges_list = [], []
    hop_counts = {1: 0, 2: 0, 3: 0}

    for pyg_data, meta in zip(test_ds, test_meta):
        t_ctx = meta["context_time_ms"]
        h_used = meta["hop"]
        hop_counts[h_used] += 1
        nodes_list.append(meta["nodes"])
        edges_list.append(meta["edges"])

        # Stage B: Data Collation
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

    pct1 = round((hop_counts[1] / len(test_ds)) * 100.0, 2)
    pct2 = round((hop_counts[2] / len(test_ds)) * 100.0, 2)
    pct3 = round((hop_counts[3] / len(test_ds)) * 100.0, 2)

    rec = {
        "Backbone": backbone_name,
        "Config": config_name,
        "w_degree": weights_dict["degree_deficit"],
        "w_density": weights_dict["density_deficit"],
        "T1_P40": round(t1, 4),
        "T2_P70": round(t2, 4),
        "Seed": seed,
        "Trainable Params": params_count,
        "Train Time (s)": round(train_time, 2),
        "Best Epoch": best_epoch,
        "Best Val AUC": round(best_val_auc, 4),
        "PR-AUC": round(float(average_precision_score(test_y, probs_arr)), 4),
        "ROC-AUC": round(float(roc_auc_score(test_y, probs_arr)), 4),
        "Precision": round(float(precision_score(test_y, preds_arr, zero_division=0)), 4),
        "Recall": round(float(recall_score(test_y, preds_arr, zero_division=0)), 4),
        "F1": round(float(f1_score(test_y, preds_arr, zero_division=0)), 4),
        "Accuracy": round(float(accuracy_score(test_y, preds_arr)), 4),
        "Avg Nodes": round(float(np.mean(nodes_list)), 4),
        "Avg Edges": round(float(np.mean(edges_list)), 4),
        "Mean Context Time (ms)": round(float(np.mean(ctx_times)), 4),
        "Mean Data Prep Time (ms)": round(float(np.mean(data_times)), 4),
        "Mean Model Infer Time (ms)": round(float(np.mean(infer_times)), 4),
        "Mean E2E Latency (ms)": round(float(np.mean(e2e_times)), 4),
        "P95 E2E Latency (ms)": round(float(np.percentile(e2e_times, 95)), 4),
        "Test 1Hop Pct": pct1,
        "Test 2Hop Pct": pct2,
        "Test 3Hop Pct": pct3,
        "Hop Distribution": f"1H: {pct1}%, 2H: {pct2}%, 3H: {pct3}%",
        "cm_tn": int(cm[0, 0]),
        "cm_fp": int(cm[0, 1]),
        "cm_fn": int(cm[1, 0]),
        "cm_tp": int(cm[1, 1]),
    }
    return rec


def main():
    print("=" * 80, flush=True)
    print("TASK 4 — ACE WEIGHT SENSITIVITY SWEEP ACROSS 4 WEIGHT PAIRS (5 SEEDS)", flush=True)
    print("=" * 80, flush=True)

    transactions, graph, labels, X_all, train_idx, val_idx, test_idx, class_weights, node_to_index = load_data()
    test_df = transactions.iloc[test_idx].copy().reset_index(drop=True)
    test_tx_ids = test_df["txId"].astype(int).tolist()

    print(f"Device              : {device}", flush=True)
    print(f"Test Set Size       : {len(test_tx_ids):,} transactions", flush=True)
    print(f"Weight Pairs        : {WEIGHT_PAIRS}", flush=True)

    # Step 1: Calibrate thresholds for all 4 weight pairs independently
    calib_records = []
    calib_params = {}
    print("\n" + "-" * 70, flush=True)
    print("STEP 1: INDEPENDENT THRESHOLD CALIBRATION ON TRAINING PERIOD DATA (t <= 34)", flush=True)
    print("-" * 70, flush=True)

    for w_deg, w_dens in WEIGHT_PAIRS:
        w_dict, t1, t2, cal_rec = calibrate_weight_pair(graph, transactions, train_idx, w_deg, w_dens)
        calib_records.append(cal_rec)
        w_key = f"w_{w_deg:.2f}_{w_dens:.2f}"
        calib_params[w_key] = (w_dict, t1, t2)
        print(f"  Weights ({w_deg:.2f}, {w_dens:.2f}) -> P40 (T1): {t1:.4f} | P70 (T2): {t2:.4f} | Train Hop Breakdown: 1H={cal_rec['Train_1Hop_Pct']}%, 2H={cal_rec['Train_2Hop_Pct']}%, 3H={cal_rec['Train_3Hop_Pct']}%", flush=True)

    df_calib = pd.DataFrame(calib_records)
    df_calib.to_csv(RESULTS_DIR / "weight_sensitivity_thresholds.csv", index=False)

    # Step 2: Model Training and Evaluation across Weight Pairs & Seeds for GraphSAGE and GCN
    backbones = [
        ("GraphSAGE", GraphSAGEModel),
        ("GCN", GCNModel),
    ]

    all_metrics_records = []
    out_csv = RESULTS_DIR / "weight_sensitivity_metrics.csv"

    print("\n" + "-" * 70, flush=True)
    print("STEP 2: MULTI-SEED MODEL TRAINING & HELD-OUT TEST EVALUATION", flush=True)
    print("-" * 70, flush=True)

    for w_deg, w_dens in WEIGHT_PAIRS:
        w_key = f"w_{w_deg:.2f}_{w_dens:.2f}"
        w_dict, t1, t2 = calib_params[w_key]
        cfg_name = f"ACE ({w_deg:.2f}/{w_dens:.2f})"

        print(f"\nPre-building & Pre-batching PyG datasets for Weights ({w_deg:.2f}, {w_dens:.2f}), T1={t1:.4f}, T2={t2:.4f}...", flush=True)
        t_ds0 = time.perf_counter()
        tr_batches = build_pyg_dataset_and_prebatch(transactions, graph, labels, train_idx, node_to_index, X_all, w_dict, t1, t2)
        va_batches = build_pyg_dataset_and_prebatch(transactions, graph, labels, val_idx, node_to_index, X_all, w_dict, t1, t2)
        _, te_ds, te_meta = build_pyg_dataset_and_prebatch(transactions, graph, labels, test_idx, node_to_index, X_all, w_dict, t1, t2, is_test=True)
        print(f"  Datasets built & pre-batched in {time.perf_counter() - t_ds0:.2f}s", flush=True)

        for b_name, model_cls in backbones:
            for seed in SEEDS:
                ckpt_name = f"{b_name.lower()}_ace_w{int(w_deg*100)}_{int(w_dens*100)}_seed{seed}.pt"
                print(f"  Training & Evaluating [{b_name} | {cfg_name}] (Seed {seed})...", flush=True)
                rec = train_and_eval_model(
                    model_cls, b_name, cfg_name, ckpt_name,
                    tr_batches, va_batches, te_ds, te_meta,
                    w_dict, t1, t2, class_weights, seed
                )
                all_metrics_records.append(rec)
                print(f"    [{b_name} Seed {seed}] PR-AUC: {rec['PR-AUC']:.4f} | ROC-AUC: {rec['ROC-AUC']:.4f} | F1: {rec['F1']:.4f} | Latency: {rec['Mean E2E Latency (ms)']:.2f}ms | Hop: {rec['Hop Distribution']}", flush=True)

        # Free memory before next weight pair
        del tr_batches, va_batches, te_ds, te_meta
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

        # Save metrics incrementally
        df_metrics = pd.DataFrame(all_metrics_records)
        df_metrics.to_csv(out_csv, index=False)

    # Step 3: Compute Summary Aggregations
    df_metrics = pd.DataFrame(all_metrics_records)
    df_metrics.to_csv(out_csv, index=False)

    metric_cols = ["PR-AUC", "ROC-AUC", "Precision", "Recall", "F1", "Accuracy", "Avg Nodes", "Avg Edges", "Mean E2E Latency (ms)", "P95 E2E Latency (ms)"]
    summary_dict = {}

    for b_name, _ in backbones:
        summary_dict[b_name] = {}
        for w_deg, w_dens in WEIGHT_PAIRS:
            sub = df_metrics[(df_metrics["Backbone"] == b_name) & (df_metrics["w_degree"] == w_deg)]
            w_key = f"w_{w_deg:.2f}_{w_dens:.2f}"
            _, t1, t2 = calib_params[w_key]

            summary_dict[b_name][w_key] = {
                "w_degree": w_deg,
                "w_density": w_dens,
                "T1_P40": round(t1, 4),
                "T2_P70": round(t2, 4),
                "Hop Distribution": sub["Hop Distribution"].iloc[0],
            }

            for col in metric_cols:
                vals = sub[col].values
                m_val = float(np.mean(vals))
                s_val = float(np.std(vals))
                summary_dict[b_name][w_key][col] = {
                    "mean": round(m_val, 4),
                    "std": round(s_val, 4),
                    "str": f"{m_val:.4f} ± {s_val:.4f}",
                }

    out_json = RESULTS_DIR / "weight_sensitivity_summary.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(summary_dict, f, indent=2)

    print("\n" + "=" * 80, flush=True)
    print("TASK 4 — ACE WEIGHT SENSITIVITY SWEEP COMPLETED SUCCESSFULLY.", flush=True)
    print(f"  - Thresholds CSV : {RESULTS_DIR / 'weight_sensitivity_thresholds.csv'}", flush=True)
    print(f"  - Metrics CSV    : {out_csv}", flush=True)
    print(f"  - Summary JSON   : {out_json}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
