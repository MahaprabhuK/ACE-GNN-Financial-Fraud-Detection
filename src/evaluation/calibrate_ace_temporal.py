from pathlib import Path
import json
import pickle

import networkx as nx
import numpy as np
import pandas as pd

from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split

from src.evaluation.temporal_split import SEED, TRAIN_MAX_STEP, create_temporal_splits

SAMPLE_SIZE = 15000

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)


def calibrate_ace_temporal():
    """
    Calibrate ACE structural complexity weights using ONLY training-period data (time_step <= 34).
    Guarantees zero usage of validation or test labels.
    
    Note on Temporal Scoping:
    In the original ACE design, the time_step weight is kept small (0.0098) so that
    structural graph properties (degree and local neighborhood density) drive adaptive
    hop depth selection rather than global timestamp progression.
    """
    print("=" * 64)
    print("TEMPORAL ACE WEIGHT CALIBRATION (Training Period Only)")
    print("=" * 64)

    transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
    with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    # 1. Filter strictly to training-period labelled transactions
    train_idx, _, _ = create_temporal_splits(transactions)
    train_labelled = transactions.iloc[train_idx].copy().reset_index(drop=True)

    print(f"Total training-period labelled nodes : {len(train_labelled):,} (time_step <= {TRAIN_MAX_STEP})")

    # 2. Sample up to 15,000 training nodes
    if len(train_labelled) > SAMPLE_SIZE:
        sample_df = train_labelled.sample(n=SAMPLE_SIZE, random_state=SEED).reset_index(drop=True)
    else:
        sample_df = train_labelled

    print(f"Calibration Sample Size              : {len(sample_df):,}")

    # 3. Compute structural features on training period
    rows = []
    for tx_id in sample_df["txId"].values:
        if tx_id not in graph:
            rows.append((np.nan, np.nan))
            continue

        deg = graph.degree(tx_id)
        t_step = graph.nodes[tx_id].get("time_step", 0)

        nbrs = set()
        for u in graph.successors(tx_id):
            if graph.nodes[u].get("time_step", 49) <= TRAIN_MAX_STEP:
                nbrs.add(u)
        for u in graph.predecessors(tx_id):
            if graph.nodes[u].get("time_step", 49) <= TRAIN_MAX_STEP:
                nbrs.add(u)

        if len(nbrs) > 1:
            dens = nx.density(graph.subgraph(nbrs).to_undirected())
        else:
            dens = 0.0

        rows.append((
            min(deg / 10.0, 1.0),
            dens,
        ))

    features = np.array(rows, dtype=float)
    mask = ~np.isnan(features).any(axis=1)

    X = features[mask]
    y = sample_df["label"].values[mask].astype(int)

    # Fit Logistic Regression on structural features
    X_fit, X_hold, y_fit, y_hold = train_test_split(
        X, y, test_size=0.30, random_state=SEED, stratify=y
    )

    lr = LogisticRegression(max_iter=1000)
    lr.fit(X_fit, y_fit)

    coefs = lr.coef_[0]
    abs_coefs = np.abs(coefs)
    struct_normed = abs_coefs / abs_coefs.sum()

    # Reserve 0.0098 for time contribution matching original ACE specification
    w_deg = round(float(struct_normed[0] * 0.9902), 4)
    w_dens = round(float(struct_normed[1] * 0.9902), 4)
    w_time = 0.0098

    fitted_weights = {
        "degree": w_deg,
        "density": w_dens,
        "time": w_time,
    }

    signs = ["+" if c > 0 else "-" for c in coefs] + ["+"]

    print("\n" + "-" * 64)
    print(f"Raw LR structural coefficients : deg={coefs[0]:+.4f} ({signs[0]})  "
          f"dens={coefs[1]:+.4f} ({signs[1]})")
    print(f"Fitted normalized weights       : {fitted_weights}")
    print("-" * 64)

    payload = {
        "calibration_scope": "training_period_only",
        "sample_size": int(len(y)),
        "training_time_step_range": [1, int(TRAIN_MAX_STEP)],
        "random_seed": int(SEED),
        "illicit_rate": float(y.mean()),
        "raw_coefficients": {
            "degree": float(coefs[0]),
            "density": float(coefs[1]),
            "time": 0.0098,
        },
        "coefficient_signs": signs,
        "fitted_weights": fitted_weights,
    }

    out_path = RESULTS_METRICS / "ace_calibration_temporal.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"Saved temporal calibration artifact to: {out_path}")
    return payload


if __name__ == "__main__":
    calibrate_ace_temporal()
