"""
Corrected ACE Calibration & Threshold Derivation Module

Fits Formulation C weights and derives T1 (P40) / T2 (P70) thresholds
using TRAINING DATA ONLY (time_step 1..34).
Saves artifacts to results/temporal_corrected/.
"""
from pathlib import Path
import json
import pickle
import numpy as np
import pandas as pd

from src.evaluation.temporal_split import create_temporal_splits, SEED, TRAIN_MAX_STEP
from src.ace.temporal_adaptive_context_corrected import calculate_corrected_complexity

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
CORRECTED_RESULTS = PROJECT_ROOT / "results" / "temporal_corrected"
CORRECTED_RESULTS.mkdir(parents=True, exist_ok=True)


def run_corrected_calibration():
    print("=" * 70)
    print("CORRECTED ACE CALIBRATION & THRESHOLD DERIVATION (Training Only)")
    print("=" * 70)

    transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
    with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    # 1. Filter strictly to training-period labelled transactions (steps 1..34)
    train_idx, val_idx, test_idx = create_temporal_splits(transactions)
    train_df = transactions.iloc[train_idx].copy().reset_index(drop=True)

    print(f"Training labelled transactions : {len(train_df):,} (time_step <= {TRAIN_MAX_STEP})")
    print(f"Validation labelled (UNTOUCHED): {len(val_idx):,}")
    print(f"Test labelled       (UNTOUCHED): {len(test_idx):,}")

    # Formulation C weights
    weights = {"degree_deficit": 0.70, "density_deficit": 0.30}

    # Compute complexity on ALL training transactions
    print("\nComputing Formulation C complexity scores on ALL training transactions...")
    train_comps = []
    for idx, row in train_df.iterrows():
        tx_id = int(row["txId"])
        t_step = int(row["time_step"])
        comp = calculate_corrected_complexity(
            graph, tx_id, weights=weights, max_time_step=t_step
        )
        train_comps.append(comp)

    train_comps = np.array(train_comps, dtype=float)

    # Calculate exact percentiles
    t1 = float(np.percentile(train_comps, 40))
    t2 = float(np.percentile(train_comps, 70))

    print(f"\nFormulation C Score Distribution on TRAIN:")
    print(f"  Min   : {train_comps.min():.4f}")
    print(f"  Max   : {train_comps.max():.4f}")
    print(f"  Mean  : {train_comps.mean():.4f}")
    print(f"  Std   : {train_comps.std():.4f}")
    print(f"  P40 (T1, 1H/2H Boundary) : {t1:.4f}")
    print(f"  P70 (T2, 2H/3H Boundary) : {t2:.4f}")

    # Verify train hop breakdown under P40/P70
    h1_cnt = int((train_comps < t1).sum())
    h2_cnt = int(((train_comps >= t1) & (train_comps < t2)).sum())
    h3_cnt = int((train_comps >= t2).sum())
    total_tr = len(train_comps)

    print(f"\nTRAIN Hop Distribution under Derived Thresholds:")
    print(f"  1-Hop : {h1_cnt:,} ({h1_cnt / total_tr * 100.0:.2f}%)")
    print(f"  2-Hop : {h2_cnt:,} ({h2_cnt / total_tr * 100.0:.2f}%)")
    print(f"  3-Hop : {h3_cnt:,} ({h3_cnt / total_tr * 100.0:.2f}%)")

    # 2. Save Calibration Payload
    calib_payload = {
        "formulation": "Formulation C (Directional Structural Complexity)",
        "formula": "C(v) = 0.70 * (1 - x_degree) + 0.30 * (1 - x_density)",
        "calibration_scope": "training_period_only",
        "training_time_step_range": [1, int(TRAIN_MAX_STEP)],
        "training_sample_size": int(len(train_comps)),
        "weights": weights,
        "rationale": "Sizes graph context based on structural requirement: peripheral/sparse transactions need wider multi-hop context to aggregate neighborhood evidence."
    }

    calib_path = CORRECTED_RESULTS / "ace_calibration_corrected.json"
    with open(calib_path, "w", encoding="utf-8") as f:
        json.dump(calib_payload, f, indent=2)

    # 3. Save Threshold Payload
    thresh_payload = {
        "rule": "train_quantile_p40_p70",
        "threshold_1": round(t1, 4),
        "threshold_2": round(t2, 4),
        "exact_p40_value": t1,
        "exact_p70_value": t2,
        "calibration_scope": "training_period_only",
        "train_hop_distribution": {
            "counts": {"1": h1_cnt, "2": h2_cnt, "3": h3_cnt},
            "pcts": {
                "1": round(h1_cnt / total_tr * 100.0, 2),
                "2": round(h2_cnt / total_tr * 100.0, 2),
                "3": round(h3_cnt / total_tr * 100.0, 2)
            }
        }
    }

    thresh_path = CORRECTED_RESULTS / "ace_thresholds_corrected.json"
    with open(thresh_path, "w", encoding="utf-8") as f:
        json.dump(thresh_payload, f, indent=2)

    print(f"\nArtifacts Saved:")
    print(f"  - {calib_path}")
    print(f"  - {thresh_path}")

    return t1, t2, calib_payload, thresh_payload


if __name__ == "__main__":
    run_corrected_calibration()
