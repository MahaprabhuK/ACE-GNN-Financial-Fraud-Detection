from pathlib import Path
import json
import pickle
import time

import numpy as np
import pandas as pd
import torch

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import roc_auc_score, average_precision_score

from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel
from src.models.ace_gnn import subgraph_to_pyg
from src.ace.adaptive_context import extract_adaptive_subgraph


SEED = 42

SAMPLE_SIZE = 1500

MASK_LEVELS = [0.0, 0.30, 0.50, 0.70]

TOP_K = 10

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

RESULTS_MODELS = PROJECT_ROOT / "results" / "models"

RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"

RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"


print("=" * 64)
print("ROBUSTNESS UNDER FEATURE MISSINGNESS")
print("deployment scenario: partial / thin customer data")
print("=" * 64)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)


# ============================================================
# DATA (identical alignment + sample as the other benchmarks)
# ============================================================

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
    graph = pickle.load(f)

node_ids = list(graph.nodes())

node_to_index = {
    node_id: index for index, node_id in enumerate(node_ids)
}

transactions = transactions[
    transactions["txId"].isin(node_to_index)
].copy()

transactions["node_index"] = transactions["txId"].map(node_to_index)

transactions = transactions.sort_values("node_index").reset_index(drop=True)

labels = transactions["label"].values.astype(np.int64)

feature_columns = [f"feature_{i}" for i in range(1, 166)]

X_all = transactions[feature_columns].values.astype(np.float32)

train_idx, val_idx, test_idx = create_splits(labels)

test_labels = labels[test_idx]

rng_sample = np.random.RandomState(SEED)

chosen = []

for class_value in (0, 1):

    class_indices = test_idx[test_labels == class_value]

    take = min(len(class_indices), SAMPLE_SIZE // 2)

    pick = rng_sample.choice(class_indices, size=take, replace=False)

    chosen.extend(pick.tolist())

eval_indices = np.array(sorted(chosen))

eval_tx_ids = transactions.iloc[eval_indices]["txId"].astype(int).tolist()

y_true = labels[eval_indices]

X_train = X_all[train_idx]

y_train = labels[train_idx]

X_eval_clean = X_all[eval_indices]

print(f"Eval sample : {len(eval_tx_ids):,} ({int(y_true.sum())} illicit)")


# ============================================================
# MASK GENERATOR · same mask rate per level
# ============================================================

def masked_eval_matrix(level):

    if level <= 0:

        return X_eval_clean

    rng = np.random.RandomState(1000 + int(level * 100))

    drop = rng.rand(*X_eval_clean.shape) < level

    masked = X_eval_clean.copy()

    masked[drop] = 0.0

    return masked


# ============================================================
# TABULAR MODELS · trained once on clean data
# ============================================================

print("\nTraining tabular models on clean data ...")

gbm = HistGradientBoostingClassifier(
    max_iter=300,
    learning_rate=0.1,
    random_state=SEED,
).fit(X_train, y_train)

lr = Pipeline([
    ("scale", StandardScaler()),
    ("clf", LogisticRegression(max_iter=2000)),
]).fit(X_train, y_train)

results_rows = []


# ============================================================
# GCN · deployed checkpoint, adaptive-subgraph inference with
# identically-masked node features (neighbours included)
# ============================================================

model = GCNModel(
    input_dim=165,
    hidden_dim=64,
    output_dim=2,
).to(device)

model.load_state_dict(
    torch.load(
        RESULTS_MODELS / "baseline_gcn.pt",
        map_location=device,
    )
)

model.eval()


def gcn_probs_with_mask(level):

    rng = np.random.RandomState(2000 + int(level * 100))

    probs = []

    start = time.perf_counter()

    for tx_id in eval_tx_ids:

        subgraph, _, _ = extract_adaptive_subgraph(
            graph,
            tx_id,
            top_k=TOP_K,
        )

        if level > 0:

            for node in subgraph.nodes():

                if rng.rand() < level:

                    attributes = subgraph.nodes[node]

                    for column in feature_columns:

                        attributes[column] = 0.0

        data, _ = subgraph_to_pyg(subgraph)

        central_index = list(subgraph.nodes()).index(tx_id)

        data = data.to(device)

        with torch.no_grad():

            output = model(data.x, data.edge_index)

            probs.append(
                torch.softmax(output, dim=1)[central_index, 1].item()
            )

    latency_ms = (
        (time.perf_counter() - start) / len(eval_tx_ids) * 1000
    )

    return np.array(probs), latency_ms


# ============================================================
# SWEEP
# ============================================================

for level in MASK_LEVELS:

    label_pct = int(level * 100)

    X_masked = masked_eval_matrix(level)

    row = {"mask_pct": label_pct}

    row["gbm"] = roc_auc_score(y_true, gbm.predict_proba(X_masked)[:, 1])

    row["gbm_pr"] = average_precision_score(
        y_true, gbm.predict_proba(X_masked)[:, 1]
    )

    row["lr"] = roc_auc_score(y_true, lr.predict_proba(X_masked)[:, 1])

    gcn_p, gcn_latency = gcn_probs_with_mask(level)

    row["gcn"] = roc_auc_score(y_true, gcn_p)

    row["gcn_pr"] = average_precision_score(y_true, gcn_p)

    row["gcn_latency_ms"] = round(gcn_latency, 2)

    results_rows.append(row)

    print(
        f"mask {label_pct:>3d}% | "
        f"AUC  GBM {row['gbm']:.4f}  LR {row['lr']:.4f}  "
        f"GCN {row['gcn']:.4f} | "
        f"PR  GBM {row['gbm_pr']:.4f}  GCN {row['gcn_pr']:.4f}"
    )


df = pd.DataFrame(results_rows).set_index("mask_pct")

df.to_csv(
    RESULTS_METRICS / "robustness_masking.csv",
    float_format="%.6f",
)

with open(
    RESULTS_METRICS / "robustness_masking.json",
    "w",
    encoding="utf-8",
) as f:

    json.dump(
        [
            {
                key: (
                    float(value)
                    if isinstance(value, (int, float, np.floating))
                    else value
                )
                for key, value in row.items()
            }
            for row in results_rows
        ],
        f,
        indent=2,
    )


# ============================================================
# FIGURE
# ============================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

fig, ax = plt.subplots(figsize=(7.2, 4.6))

x = df.index.values

ax.plot(x, df["gcn"], marker="o", lw=2.4, color="#007aff",
        label="ACE-GNN stack (graph context)")

ax.plot(x, df["gbm"], marker="s", lw=2, color="#6e6e73",
        label="Gradient Boosting (tabular)")

ax.plot(x, df["lr"], marker="^", lw=2, color="#ff9f0a",
        label="Logistic Regression (tabular)")

ax.set_xlabel("Share of features zeroed at inference (%)")

ax.set_ylabel("ROC-AUC")

ax.set_title("Graceful degradation · graph context vs feature-only models")

ax.set_xticks(x)

ax.legend(frameon=False, fontsize=9)

ax.spines[["top", "right"]].set_visible(False)

for xi, vi in zip(x, df["gcn"]):

    ax.annotate(f"{vi:.3f}", (xi, vi), textcoords="offset points",
                xytext=(0, -14), ha="center", fontsize=8, color="#007aff")

fig.tight_layout()

fig.savefig(RESULTS_FIGURES / "robustness_masking.png", dpi=170)

plt.close(fig)

print(f"\nSaved: {RESULTS_METRICS / 'robustness_masking.csv'}")
print(f"Saved: {RESULTS_FIGURES / 'robustness_masking.png'}")
