from pathlib import Path
import numpy as np
import pandas as pd

# ============================================================
# TEMPORAL SPLIT CONFIGURATION
# ============================================================
# Elliptic Dataset has 49 time steps.
# Strict chronological split:
#   Train      : time_step 1  .. 34 (~64.2% of labelled transactions)
#   Validation : time_step 35 .. 40 (~14.4% of labelled transactions)
#   Test       : time_step 41 .. 49 (~21.4% of labelled transactions)
#
# Guarantees: max(Train time_step) < min(Val time_step) < min(Test time_step)

TRAIN_MAX_STEP = 34
VAL_MAX_STEP = 40

SEED = 42


def create_temporal_splits(transactions_df):
    """
    Create strict chronological train / validation / test splits based on transaction time_step.

    Parameters
    ----------
    transactions_df : pd.DataFrame
        DataFrame containing 'txId', 'time_step', and 'label'.

    Returns
    -------
    train_idx : np.ndarray
        Indices of labelled training transactions.
    val_idx : np.ndarray
        Indices of labelled validation transactions.
    test_idx : np.ndarray
        Indices of labelled test transactions.
    """
    labelled_mask = (transactions_df["label"] != -1).values
    time_steps = transactions_df["time_step"].values

    train_mask = labelled_mask & (time_steps <= TRAIN_MAX_STEP)
    val_mask = (
        labelled_mask
        & (time_steps > TRAIN_MAX_STEP)
        & (time_steps <= VAL_MAX_STEP)
    )
    test_mask = labelled_mask & (time_steps > VAL_MAX_STEP)

    train_idx = np.where(train_mask)[0]
    val_idx = np.where(val_mask)[0]
    test_idx = np.where(test_mask)[0]

    return train_idx, val_idx, test_idx


def get_temporal_split_summary(transactions_df):
    """
    Return detailed summary dictionary of the temporal split.
    """
    train_idx, val_idx, test_idx = create_temporal_splits(transactions_df)

    def summarize(indices, name, step_min, step_max):
        sub = transactions_df.iloc[indices]
        labels = sub["label"].values
        licit = int((labels == 0).sum())
        illicit = int((labels == 1).sum())
        steps = sub["time_step"].values
        return {
            "split": name,
            "total_labelled": len(indices),
            "licit_count": licit,
            "illicit_count": illicit,
            "illicit_ratio": round(illicit / len(indices), 4) if len(indices) > 0 else 0.0,
            "time_step_range": [step_min, step_max],
            "actual_min_step": int(steps.min()) if len(steps) > 0 else None,
            "actual_max_step": int(steps.max()) if len(steps) > 0 else None,
        }

    return {
        "train": summarize(train_idx, "Train", 1, TRAIN_MAX_STEP),
        "validation": summarize(val_idx, "Validation", TRAIN_MAX_STEP + 1, VAL_MAX_STEP),
        "test": summarize(test_idx, "Test", VAL_MAX_STEP + 1, 49),
    }


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    processed_path = project_root / "data" / "processed" / "processed_transactions.csv"

    if processed_path.exists():
        df = pd.read_csv(processed_path)
        summary = get_temporal_split_summary(df)

        print("=" * 60)
        print("TEMPORAL SPLIT SUMMARY")
        print("=" * 60)
        for name, info in summary.items():
            print(f"\n{info['split'].upper()} SPLIT:")
            print(f"  Time Step Range : {info['actual_min_step']} to {info['actual_max_step']}")
            print(f"  Total Labelled  : {info['total_labelled']:,}")
            print(f"  Licit Count     : {info['licit_count']:,}")
            print(f"  Illicit Count   : {info['illicit_count']:,}")
            print(f"  Illicit Ratio   : {info['illicit_ratio']:.4f}")
