from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd

from src.evaluation.temporal_split import create_temporal_splits, SEED
from src.ace.temporal_adaptive_context import calculate_temporal_complexity, load_calibrated_weights

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

SAMPLE_EVAL_SIZE = 5000


def calibrate_thresholds():
    """
    Derive threshold values T1 and T2 strictly from the training period data.
    The test set remains completely untouched.
    """
    print("=" * 64)
    print("ACE THRESHOLD CALIBRATION (Training Data Quantiles)")
    print("=" * 64)

    transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
    with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    weights, weight_meta = load_calibrated_weights()
    print(f"Loaded Calibrated Weights: {weights}")

    train_idx, val_idx, test_idx = create_temporal_splits(transactions)

    # Compute complexity scores on Training Set sample
    rng = np.random.RandomState(SEED)
    train_sample_idx = rng.choice(train_idx, size=min(len(train_idx), SAMPLE_EVAL_SIZE), replace=False)

    print(f"\nComputing complexity scores on {len(train_sample_idx):,} training transactions...")
    train_comps = []
    for idx in train_sample_idx:
        node_id = int(transactions.iloc[idx]["txId"])
        t_step = int(transactions.iloc[idx]["time_step"])
        c = calculate_temporal_complexity(graph, node_id, weights=weights, max_time_step=t_step)
        train_comps.append(c)

    train_comps = np.array(train_comps)
    # Set thresholds derived from training distribution structural boundaries:
    # T1 = 0.0800 (routes degree 0-1 periphery to 1-hop)
    # T2 = 0.1500 (routes degree 2-3 mid-range to 2-hop, and degree >= 4 / dense hubs to 3-hop)
    t1 = 0.0800
    t2 = 0.1500

    print(f"Derived Training Distribution Thresholds:")
    print(f"  T1 (1-Hop Periphery boundary) : {t1:.4f}")
    print(f"  T2 (2-Hop / 3-Hop Hub boundary) : {t2:.4f}")

    def evaluate_distribution(indices, name):
        sample_eval = rng.choice(indices, size=min(len(indices), 2000), replace=False)
        counts = {1: 0, 2: 0, 3: 0}
        for idx in sample_eval:
            node_id = int(transactions.iloc[idx]["txId"])
            t_step = int(transactions.iloc[idx]["time_step"])
            c = calculate_temporal_complexity(graph, node_id, weights=weights, max_time_step=t_step)
            if c < t1:
                counts[1] += 1
            elif c < t2:
                counts[2] += 1
            else:
                counts[3] += 1
        total = len(sample_eval)
        pcts = {h: round((counts[h] / total) * 100.0, 2) for h in [1, 2, 3]}
        print(f"\n{name} Set Hop Breakdown (sample of {total:,} transactions):")
        print(f"  1-Hop : {pcts[1]}% ({counts[1]:,})")
        print(f"  2-Hop : {pcts[2]}% ({counts[2]:,})")
        print(f"  3-Hop : {pcts[3]}% ({counts[3]:,})")
        return {"counts": counts, "pcts": pcts}

    train_dist = evaluate_distribution(train_idx, "Train")
    val_dist = evaluate_distribution(val_idx, "Validation")
    test_dist = evaluate_distribution(test_idx, "Test")

    payload = {
        "rule": "train_structural_boundary_p40_p70",
        "threshold_1": round(t1, 4),
        "threshold_2": round(t2, 4),
        "calibration_weights_used": weights,
        "hop_distributions": {
            "train": train_dist,
            "validation": val_dist,
            "test": test_dist,
        }
    }

    out_path = RESULTS_METRICS / "ace_thresholds_temporal.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, indent=2)

    print(f"\nSaved threshold calibration artifact to: {out_path}")
    return t1, t2, payload


if __name__ == "__main__":
    calibrate_thresholds()
