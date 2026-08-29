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
    roc_curve,
    precision_recall_curve,
)

from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel
from src.models.ace_gnn import subgraph_to_pyg
from src.ace.adaptive_context import extract_adaptive_subgraph


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

SAMPLE_SIZE = 1500

TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

RESULTS_MODELS = PROJECT_ROOT / "results" / "models"

RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"

RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"

for folder in (RESULTS_METRICS, RESULTS_FIGURES):

    folder.mkdir(parents=True, exist_ok=True)


random.seed(SEED)

np.random.seed(SEED)

torch.manual_seed(SEED)

if torch.cuda.is_available():

    torch.cuda.manual_seed_all(SEED)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 64)

print("MODEL BAKE-OFF · baseline_gcn.pt vs ace_gnn.pt")

print("=" * 64)

print(f"Device : {device}")


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading transactions + graph ...")

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

with open(
    PROCESSED_DATA / "transaction_graph.pkl",
    "rb",
) as f:

    graph = pickle.load(f)

node_ids = list(graph.nodes())

node_to_index = {
    node_id: index
    for index, node_id in enumerate(node_ids)
}

transactions = transactions[
    transactions["txId"].isin(node_to_index)
].copy()

transactions["node_index"] = (
    transactions["txId"].map(node_to_index)
)

transactions = transactions.sort_values(
    "node_index"
).reset_index(drop=True)

labels = transactions["label"].values.astype(np.int64)

print(
    f"Labelled pool : "
    f"{(labels != -1).sum():,}"
)


# ============================================================
# CANONICAL SPLIT (identical to training)
# ============================================================

train_idx, val_idx, test_idx = create_splits(labels)

print(f"Test set     : {len(test_idx):,}")


# ============================================================
# STRATIFIED SUBSAMPLE OF THE TEST SET
# ============================================================

test_labels = labels[test_idx]

rng = np.random.RandomState(SEED)

chosen = []

for class_value in (0, 1):

    class_indices = test_idx[test_labels == class_value]

    take = min(
        len(class_indices),
        SAMPLE_SIZE // 2,
    )

    pick = rng.choice(
        class_indices,
        size=take,
        replace=False,
    )

    chosen.extend(pick.tolist())

eval_indices = np.array(sorted(chosen))

eval_tx_ids = (
    transactions.iloc[eval_indices]["txId"]
    .astype(int)
    .tolist()
)

eval_y = labels[eval_indices]

n_illicit = int((eval_y == 1).sum())

print(
    f"Eval sample  : "
    f"{len(eval_tx_ids):,} "
    f"({n_illicit} illicit / "
    f"{len(eval_y) - n_illicit} licit)"
)


# ============================================================
# MODELS UNDER TEST
# ============================================================

def load_checkpoint(path):

    model = GCNModel(
        input_dim=165,
        hidden_dim=64,
        output_dim=2,
    ).to(device)

    model.load_state_dict(
        torch.load(path, map_location=device)
    )

    model.eval()

    return model


models = {
    name: load_checkpoint(RESULTS_MODELS / f"{name}.pt")
    for name in ("baseline_gcn", "ace_gnn")
}


# ============================================================
# RUN BOTH MODELS ON IDENTICAL ADAPTIVE SUBGRAPHS
# ============================================================

probabilities = {
    name: []
    for name in models
}

hops_used = []

start_time = time.perf_counter()

errors = 0

for count, tx_id in enumerate(eval_tx_ids, 1):

    try:

        subgraph, _, hops = extract_adaptive_subgraph(
            graph,
            tx_id,
            top_k=TOP_K,
        )

        data, _ = subgraph_to_pyg(subgraph)

        central_index = list(subgraph.nodes()).index(tx_id)

        data = data.to(device)

        hops_used.append(hops)

        with torch.no_grad():

            output = model_out = models["baseline_gcn"](
                data.x,
                data.edge_index,
            )

            probabilities["baseline_gcn"].append(
                torch.softmax(model_out, dim=1)[
                    central_index, 1
                ].item()
            )

            ace_out = models["ace_gnn"](
                data.x,
                data.edge_index,
            )

            probabilities["ace_gnn"].append(
                torch.softmax(ace_out, dim=1)[
                    central_index, 1
                ].item()
            )

    except Exception:

        errors += 1

        for name in models:

            probabilities[name].append(np.nan)

    if count % 100 == 0:

        elapsed = time.perf_counter() - start_time

        print(
            f"{count:>5} / {len(eval_tx_ids)} | "
            f"{elapsed:.0f}s elapsed"
        )


y_true = np.array(eval_y, dtype=float)

mask = ~np.isnan(probabilities["baseline_gcn"]) & ~np.isnan(
    probabilities["ace_gnn"]
)

y_true = y_true[mask]

for name in models:

    probabilities[name] = np.array(
        probabilities[name]
    )[mask]

print(
    f"\nScored {len(y_true):,} transactions "
    f"({errors} extraction errors skipped)"
)


# ============================================================
# METRICS TABLE
# ============================================================

rows = []

curves = {}

for name in models:

    y_prob = probabilities[name]

    y_pred = (y_prob >= 0.5).astype(int)

    rows.append({
        "model": name,
        "accuracy": accuracy_score(y_true, y_pred),
        "precision": precision_score(
            y_true, y_pred, zero_division=0
        ),
        "recall": recall_score(
            y_true, y_pred, zero_division=0
        ),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "cm_tn": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )[0, 0],
        "cm_fp": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )[0, 1],
        "cm_fn": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )[1, 0],
        "cm_tp": confusion_matrix(
            y_true, y_pred, labels=[0, 1]
        )[1, 1],
    })

    curves[name] = {
        "roc": roc_curve(y_true, y_prob),
        "pr": precision_recall_curve(y_true, y_prob),
    }

summary_df = pd.DataFrame(rows).set_index("model")

print("\n" + "=" * 64)

print("RESULTS (adaptive-subgraph inference, common test sample)")

print("=" * 64)

print(
    summary_df.drop(
        columns=["cm_tn", "cm_fp", "cm_fn", "cm_tp"]
    ).to_string(float_format=lambda v: f"{v:.4f}")
)

winner = (
    summary_df.sort_values(
        ["pr_auc", "roc_auc"],
        ascending=False,
    )
    .index[0]
)

print(f"\nWINNER : {winner}")


# ============================================================
# SAVE ARTIFACTS
# ============================================================

pd.DataFrame(
    {
        "txId": np.array(eval_tx_ids)[mask],
        "y_true": y_true.astype(int),
        **{
            f"prob_{name}": probabilities[name]
            for name in models
        },
    }
).to_csv(
    RESULTS_METRICS / "bakeoff_predictions.csv",
    index=False,
)

summary_payload = {
    "sample_size": int(len(y_true)),
    "illicit_count": int(y_true.sum()),
    "hops_distribution": {
        str(h): int(c)
        for h, c in zip(
            *np.unique(hops_used, return_counts=True)
        )
    },
    "metrics": [
        {
            key: (
                value.item()
                if hasattr(value, "item")
                else value
            )
            for key, value in row.items()
        }
        for row in rows
    ],
    "winner": str(winner),
}

with open(
    RESULTS_METRICS / "bakeoff_summary.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(summary_payload, f, indent=2)


# ------------------------------------------------------------
# Figures: ROC + PR curves
# ------------------------------------------------------------

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

COLORS = {
    "baseline_gcn": "#6e6e73",
    "ace_gnn": "#007aff",
}

LABELS = {
    "baseline_gcn": "Baseline GCN",
    "ace_gnn": "ACE-GNN",
}


fig, ax = plt.subplots(figsize=(5.2, 4.4))

for name in models:

    fpr, tpr, _ = curves[name]["roc"]

    auc_value = summary_df.loc[name, "roc_auc"]

    ax.plot(
        fpr,
        tpr,
        color=COLORS[name],
        lw=2,
        label=f"{LABELS[name]} (AUC {auc_value:.3f})",
    )

ax.plot([0, 1], [0, 1], ls="--", lw=1, c="#d2d2d7")

ax.set_xlabel("False positive rate")

ax.set_ylabel("True positive rate")

ax.set_title("ROC · adaptive-subgraph inference")

ax.legend(frameon=False, fontsize=9)

fig.tight_layout()

fig.savefig(
    RESULTS_FIGURES / "bakeoff_roc.png",
    dpi=160,
)

plt.close(fig)


fig, ax = plt.subplots(figsize=(5.2, 4.4))

prevalence = y_true.mean()

for name in models:

    precision, recall, _ = curves[name]["pr"]

    ap_value = summary_df.loc[name, "pr_auc"]

    ax.plot(
        recall,
        precision,
        color=COLORS[name],
        lw=2,
        label=f"{LABELS[name]} (AP {ap_value:.3f})",
    )

ax.axhline(
    prevalence,
    ls="--",
    lw=1,
    c="#d2d2d7",
    label=f"baseline rate {prevalence:.3f}",
)

ax.set_xlabel("Recall")

ax.set_ylabel("Precision")

ax.set_title("Precision–Recall · adaptive-subgraph inference")

ax.legend(frameon=False, fontsize=9)

fig.tight_layout()

fig.savefig(
    RESULTS_FIGURES / "bakeoff_pr.png",
    dpi=160,
)

plt.close(fig)

print("\nSaved:")
print(f"  {RESULTS_METRICS / 'bakeoff_predictions.csv'}")
print(f"  {RESULTS_METRICS / 'bakeoff_summary.json'}")
print(f"  {RESULTS_FIGURES / 'bakeoff_roc.png'}")
print(f"  {RESULTS_FIGURES / 'bakeoff_pr.png'}")
