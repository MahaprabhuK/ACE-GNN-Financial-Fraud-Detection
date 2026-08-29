from pathlib import Path
import json
import pickle

import networkx as nx
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from src.evaluation.data_split import SEED


SAMPLE_SIZE = 15000

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"

RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

OLD_WEIGHTS = {"degree": 0.6, "density": 0.3, "time": 0.1}


print("=" * 64)
print("ACE COMPLEXITY WEIGHT CALIBRATION")
print("=" * 64)

print("\nLoading transactions + graph ...")

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
    graph = pickle.load(f)

labelled = transactions[
    transactions["label"].isin([0, 1])
].copy()

if len(labelled) > SAMPLE_SIZE:
    labelled = labelled.sample(n=SAMPLE_SIZE, random_state=SEED)

labelled = labelled.reset_index(drop=True)

print(f"Sample       : {len(labelled):,}")
print(f"Illicit rate : {(labelled['label'] == 1).mean():.4f}")

print("\nComputing components (degree, density, time) ...")

rows = []

for tx_id in labelled["txId"].values:

    if tx_id not in graph:
        rows.append((np.nan, np.nan, np.nan))
        continue

    degree = graph.degree(tx_id)

    neighbours = set()
    neighbours.update(graph.successors(tx_id))
    neighbours.update(graph.predecessors(tx_id))

    if len(neighbours) > 1:
        density = nx.density(graph.subgraph(neighbours).to_undirected())
    else:
        density = 0.0

    time_step = graph.nodes[tx_id].get("time_step", 0)

    rows.append((
        min(degree / 10.0, 1.0),
        density,
        min(time_step / 49.0, 1.0),
    ))

features = np.array(rows, dtype=float)

mask = ~np.isnan(features).any(axis=1)

X = features[mask]

y = labelled["label"].values[mask].astype(int)

print(f"Usable rows  : {len(y):,}")


def complexity_score(X, weights):
    return (
        weights["degree"] * X[:, 0]
        + weights["density"] * X[:, 1]
        + weights["time"] * X[:, 2]
    )


old_auc_holdout = None

X_fit, X_hold, y_fit, y_hold = train_test_split(
    X, y, test_size=0.30, random_state=SEED, stratify=y,
)

lr = LogisticRegression(max_iter=1000)
lr.fit(X_fit, y_fit)

coefs = lr.coef_[0]

abs_coefs = np.abs(coefs)

normed = abs_coefs / abs_coefs.sum()

NEW_WEIGHTS = {
    "degree": round(float(normed[0]), 4),
    "density": round(float(normed[1]), 4),
    "time": round(float(normed[2]), 4),
}

old_auc_holdout = roc_auc_score(y_hold, complexity_score(X_hold, OLD_WEIGHTS))
new_auc_holdout = roc_auc_score(y_hold, complexity_score(X_hold, NEW_WEIGHTS))
lr_auc_holdout = roc_auc_score(y_hold, lr.predict_proba(X_hold)[:, 1])

signs = ["+" if c > 0 else "-" for c in coefs]

print("\n" + "-" * 64)
print(f"Raw LR coefficients : deg={coefs[0]:+.4f} ({signs[0]})  "
      f"dens={coefs[1]:+.4f} ({signs[1]})  time={coefs[2]:+.4f} ({signs[2]})")
print(f"Fitted |w| normalised: {NEW_WEIGHTS}")
print(f"Hand-picked weights : {OLD_WEIGHTS}")
print("-" * 64)
print("Hold-out ROC-AUC of complexity score as illicit predictor:")
print(f"  hand-picked (0.6/0.3/0.1) : {old_auc_holdout:.4f}")
print(f"  fitted normalised         : {new_auc_holdout:.4f}")
print(f"  full logistic model       : {lr_auc_holdout:.4f}")

payload = {
    "sample_size": int(len(y)),
    "illicit_rate": float(y.mean()),
    "raw_coefficients": {
        "degree": float(coefs[0]),
        "density": float(coefs[1]),
        "time": float(coefs[2]),
    },
    "coefficient_signs": signs,
    "hand_picked_weights": OLD_WEIGHTS,
    "fitted_weights": NEW_WEIGHTS,
    "holdout_roc_auc": {
        "hand_picked": float(old_auc_holdout),
        "fitted_normalised": float(new_auc_holdout),
        "logistic_model": float(lr_auc_holdout),
    },
}

out_path = RESULTS_METRICS / "ace_calibration.json"

with open(out_path, "w", encoding="utf-8") as f:
    json.dump(payload, f, indent=2)

print(f"\nSaved: {out_path}")
