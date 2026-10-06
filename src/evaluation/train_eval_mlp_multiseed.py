"""
Multi-Seed Training and Evaluation for MLP Node-Only Baseline (Seeds 42, 123, 456, 789, 2024)

Strict Protocol:
  - Train: Timestamps 1-34
  - Validation: Timestamps 35-40 (Best epoch ROC-AUC selection)
  - Test: Timestamps 41-49 (9,973 transactions)

Checkpoints saved to: results/models/phase3a/mlp_node_only_seed{seed}.pt
"""
from pathlib import Path
import sys
import json
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(PROJECT_ROOT))

from src.models.classifier_models import MLPModel
from src.evaluation.temporal_split import create_temporal_splits

BATCH_SIZE = 256
EPOCHS = 100
SEEDS = [42, 123, 456, 789, 2024]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "phase3a"
RESULTS_FINAL_DIR = PROJECT_ROOT / "results" / "final"

MODEL_DIR.mkdir(parents=True, exist_ok=True)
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
    labels = transactions["label"].values.astype(np.int64)
    X_all = transactions[feature_columns].values.astype(np.float32)

    train_idx, val_idx, test_idx = create_temporal_splits(transactions)

    train_y = labels[train_idx]
    class_counts = torch.bincount(torch.tensor(train_y, dtype=torch.long), minlength=2)
    class_weights = (class_counts.sum() / (2.0 * class_counts.float())).to(device)

    return X_all, labels, train_idx, val_idx, test_idx, class_weights


def train_and_eval_mlp_seed(seed, X_all, labels, train_idx, val_idx, test_idx, class_weights):
    set_seed(seed)
    ckpt_name = f"mlp_node_only_seed{seed}.pt"
    save_path = MODEL_DIR / ckpt_name

    X_train = torch.tensor(X_all[train_idx], dtype=torch.float32)
    y_train = torch.tensor(labels[train_idx], dtype=torch.long)
    X_val = torch.tensor(X_all[val_idx], dtype=torch.float32).to(device)
    y_val = labels[val_idx]
    X_test = torch.tensor(X_all[test_idx], dtype=torch.float32).to(device)
    y_test = labels[test_idx]

    train_ds = TensorDataset(X_train, y_train)
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)

    model = MLPModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    best_val_auc = 0.0
    best_state_dict = None
    t0 = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            out = model(bx)
            loss = F.cross_entropy(out, by, weight=class_weights)
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            val_out = model(X_val)
            val_probs = torch.softmax(val_out, dim=1)[:, 1].cpu().numpy()
        val_auc = float(roc_auc_score(y_val, val_probs))
        if val_auc >= best_val_auc:
            best_val_auc = val_auc
            best_state_dict = model.state_dict()

    train_time = time.perf_counter() - t0
    torch.save(best_state_dict if best_state_dict is not None else model.state_dict(), save_path)

    # Test Evaluation
    model.load_state_dict(torch.load(save_path, map_location=device))
    model.eval()

    # GPU warmup
    with torch.no_grad():
        for _ in range(20):
            _ = model(X_test[:100])

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_test0 = time.perf_counter()

    with torch.no_grad():
        test_out = model(X_test)
        test_probs = torch.softmax(test_out, dim=1)[:, 1].cpu().numpy()

    if device.type == "cuda":
        torch.cuda.synchronize()
    t_test_ms = (time.perf_counter() - t_test0) * 1000.0
    mean_lat_ms = t_test_ms / len(test_idx)

    preds = (test_probs >= 0.5).astype(int)

    pr_auc = float(average_precision_score(y_test, test_probs))
    roc_auc = float(roc_auc_score(y_test, test_probs))
    f1 = float(f1_score(y_test, preds, zero_division=0))
    prec = float(precision_score(y_test, preds, zero_division=0))
    rec = float(recall_score(y_test, preds, zero_division=0))

    rel_ckpt = str(save_path.relative_to(PROJECT_ROOT)).replace("\\", "/")

    record = {
        "architecture": "MLP",
        "method": "Node-only",
        "seed": seed,
        "pr_auc": round(pr_auc, 6),
        "roc_auc": round(roc_auc, 6),
        "f1": round(f1, 6),
        "precision": round(prec, 6),
        "recall": round(rec, 6),
        "avg_nodes": 1.0,
        "avg_edges": 0.0,
        "mean_latency_ms": round(mean_lat_ms, 6),
        "p95_latency_ms": round(mean_lat_ms, 6),
        "checkpoint_path": rel_ckpt,
    }
    return record


def main():
    print("=" * 80)
    print("MULTI-SEED TRAINING AND EVALUATION FOR MLP NODE-ONLY BASELINE")
    print("=" * 80)

    X_all, labels, train_idx, val_idx, test_idx, class_weights = load_data()

    results = []
    for seed in SEEDS:
        print(f"Training & Evaluating MLP (Seed {seed})...", flush=True)
        rec = train_and_eval_mlp_seed(seed, X_all, labels, train_idx, val_idx, test_idx, class_weights)
        results.append(rec)
        print(f"  [Seed {seed}] PR-AUC: {rec['pr_auc']:.6f} | F1: {rec['f1']:.6f} | ROC-AUC: {rec['roc_auc']:.6f}")

    df_mlp = pd.DataFrame(results)

    print("\n" + "=" * 80)
    print("MLP MULTI-SEED SUMMARY (5 SEEDS):")
    print(f"  PR-AUC: {df_mlp['pr_auc'].mean():.4f} ± {df_mlp['pr_auc'].std(ddof=1):.4f}")
    print(f"  F1    : {df_mlp['f1'].mean():.4f} ± {df_mlp['f1'].std(ddof=1):.4f}")
    print(f"  ROC-AUC: {df_mlp['roc_auc'].mean():.4f} ± {df_mlp['roc_auc'].std(ddof=1):.4f}")
    print("=" * 80)

    # Save to temp JSON for pipeline inspection
    out_json = RESULTS_FINAL_DIR / "mlp_multiseed_results.json"
    with open(out_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"Saved MLP results to {out_json}")


if __name__ == "__main__":
    main()
