from pathlib import Path
import json
import pickle
import time

import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import (
    RandomForestClassifier,
    HistGradientBoostingClassifier,
)
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
)

from src.evaluation.data_split import create_splits


SEED = 42

SAMPLE_SIZE = 1500

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"

RESULTS_FIGURES = PROJECT_ROOT / "results" / "figures"

RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

RESULTS_FIGURES.mkdir(parents=True, exist_ok=True)


print("=" * 64)
print("BASELINE BENCHMARK · existing approaches vs ACE-GNN stack")
print("=" * 64)


# ============================================================
# LOAD + ALIGN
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

feature_columns = [
    f"feature_{i}" for i in range(1, 166)
]

X_all = transactions[feature_columns].values.astype(np.float32)


train_idx, val_idx, test_idx = create_splits(labels)


# ============================================================
# RECREATE THE EXACT BAKE-OFF EVAL SAMPLE
# ============================================================

test_labels = labels[test_idx]

rng = np.random.RandomState(SEED)

chosen = []

for class_value in (0, 1):

    class_indices = test_idx[test_labels == class_value]

    take = min(len(class_indices), SAMPLE_SIZE // 2)

    pick = rng.choice(class_indices, size=take, replace=False)

    chosen.extend(pick.tolist())

eval_indices = np.array(sorted(chosen))

eval_tx_ids = (
    transactions.iloc[eval_indices]["txId"].astype(int).tolist()
)

y_true = labels[eval_indices]

X_eval = X_all[eval_indices]

X_train = X_all[train_idx]

y_train = labels[train_idx]

n_illicit = int((y_true == 1).sum())

print(
    f"Train : {len(train_idx):,} | "
    f"Eval sample : {len(eval_tx_ids):,} "
    f"({n_illicit} illicit)"
)


# ============================================================
# DEPLOYED GCN PROBABILITIES (from the bake-off artifact)
# ============================================================

bakeoff = pd.read_csv(
    RESULTS_METRICS / "bakeoff_predictions.csv"
)

gcn_prob_map = dict(
    zip(
        bakeoff["txId"].astype(int),
        bakeoff["prob_baseline_gcn"],
    )
)

model_probs = {}

model_probs["ACE-GNN stack (deployed GCN)"] = np.array(
    [gcn_prob_map[tx] for tx in eval_tx_ids]
)

baseline_meta = {}


# ============================================================
# CLASSICAL BASELINES ON RAW FEATURES (graph-blind)
# ============================================================

def lr_factory():

    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, C=1.0)),
    ])


def rf_factory():

    return RandomForestClassifier(
        n_estimators=300,
        max_depth=None,
        min_samples_leaf=2,
        n_jobs=-1,
        random_state=SEED,
    )


def gbm_factory():

    return HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        random_state=SEED,
    )


def mlp_factory():

    return Pipeline([
        ("scale", StandardScaler()),
        ("clf", MLPClassifier(
            hidden_layer_sizes=(128, 64),
            max_iter=200,
            early_stopping=True,
            random_state=SEED,
        )),
    ])


baselines = {
    "Logistic Regression (tabular)": lr_factory,
    "Random Forest (tabular)": rf_factory,
    "Gradient Boosting (tabular)": gbm_factory,
    "MLP (tabular)": mlp_factory,
}

for name, factory in baselines.items():

    print(f"\nTraining {name} ...")

    start = time.perf_counter()

    model = factory().fit(X_train, y_train)

    train_time = time.perf_counter() - start

    warm = model.predict_proba(X_eval[:16])[:, 1]

    start = time.perf_counter()

    probs = model.predict_proba(X_eval)[:, 1]

    latency_us = (time.perf_counter() - start) / len(X_eval) * 1e6

    model_probs[name] = probs

    print(
        f"  trained in {train_time:.1f}s | "
        f"serving latency {latency_us:.0f} us/tx"
    )

    baseline_meta[name] = {
        "train_seconds": round(train_time, 2),
        "latency_us_per_tx": round(latency_us, 1),
    }


# ============================================================
# METRICS TABLE
# ============================================================

rows = []

for name, y_prob in model_probs.items():

    y_pred = (y_prob >= 0.5).astype(int)

    rows.append({
        "model": name,
        "roc_auc": roc_auc_score(y_true, y_prob),
        "pr_auc": average_precision_score(y_true, y_prob),
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1": f1_score(y_true, y_pred, zero_division=0),
        "accuracy": accuracy_score(y_true, y_pred),
    })

summary = pd.DataFrame(rows).set_index("model")

summary = summary.sort_values("pr_auc", ascending=False)

print("\n" + "=" * 64)
print("RESULTS · identical eval sample, identical split")
print("=" * 64)
print(summary.to_string(float_format=lambda v: f"{v:.4f}"))

summary.to_csv(
    RESULTS_METRICS / "baseline_comparison.csv",
    float_format="%.6f",
)

payload = {
    "sample_size": int(len(y_true)),
    "illicit_count": int(n_illicit),
    "results": [
        {
            key: (
                float(value)
                if key != "model"
                else value
            )
            for key, value in row.items()
        }
        for row in rows
    ],
    "baseline_meta": baseline_meta,
}

with open(RESULTS_METRICS / "baseline_comparison.json", "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)


# ============================================================
# FIGURE · grouped bars ROC-AUC / PR-AUC
# ============================================================

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

short_names = {
    "ACE-GNN stack (deployed GCN)": "ACE-GNN\n(deployed)",
    "Gradient Boosting (tabular)": "Grad. Boost\n(tabular)",
    "Random Forest (tabular)": "Rand. Forest\n(tabular)",
    "MLP (tabular)": "MLP\n(tabular)",
    "Logistic Regression (tabular)": "Log. Regr.\n(tabular)",
}

fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))

order = summary.index.tolist()

colors = [
    "#007aff" if "ACE-GNN" in name else "#c7c7cc"
    for name in order
]

x = np.arange(len(order))

for ax, metric, title in zip(
    axes,
    ("roc_auc", "pr_auc"),
    ("ROC-AUC  (higher is better)", "PR-AUC  (higher is better)"),
):

    values = summary.loc[order, metric].values

    ax.bar(x, values, color=colors, width=0.62)

    ax.set_ylim(min(values) - 0.05, 1.0)

    ax.set_xticks(x)

    ax.set_xticklabels(
        [short_names.get(n, n) for n in order],
        fontsize=8,
    )

    ax.set_title(title, fontsize=10)

    for xi, vi in zip(x, values):

        ax.text(xi, vi + 0.008, f"{vi:.3f}", ha="center", fontsize=8)

    ax.spines[["top", "right"]].set_visible(False)

fig.suptitle(
    "Existing approaches vs ACE-GNN stack · same split, same test sample",
    fontsize=11,
)

fig.tight_layout()

fig.savefig(
    RESULTS_FIGURES / "baseline_comparison.png",
    dpi=170,
)

plt.close(fig)

print(f"\nSaved: {RESULTS_METRICS / 'baseline_comparison.csv'}")
print(f"Saved: {RESULTS_METRICS / 'baseline_comparison.json'}")
print(f"Saved: {RESULTS_FIGURES / 'baseline_comparison.png'}")
