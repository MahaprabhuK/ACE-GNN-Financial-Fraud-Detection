from pathlib import Path
import pandas as pd

# ----------------------------------------------------
# Project Paths
# ----------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

PROCESSED_DATA.mkdir(parents=True, exist_ok=True)

# ----------------------------------------------------
# Load Dataset
# ----------------------------------------------------

print("Loading datasets...")

classes = pd.read_csv(RAW_DATA / "elliptic_txs_classes.csv")
features = pd.read_csv(
    RAW_DATA / "elliptic_txs_features.csv",
    header=None
)
edgelist = pd.read_csv(
    RAW_DATA / "elliptic_txs_edgelist.csv"
)

print("Datasets loaded successfully.\n")

# ----------------------------------------------------
# Rename Feature Columns
# ----------------------------------------------------

feature_columns = (
    ["txId", "time_step"] +
    [f"feature_{i}" for i in range(1, 166)]
)

features.columns = feature_columns

# ----------------------------------------------------
# Merge Features and Classes
# ----------------------------------------------------

dataset = pd.merge(
    features,
    classes,
    on="txId",
    how="left"
)

# ----------------------------------------------------
# Encode Class Labels
# ----------------------------------------------------

label_mapping = {
    "unknown": -1,
    "2": 0,
    "1": 1
}

dataset["label"] = dataset["class"].astype(str).map(label_mapping)

# ----------------------------------------------------
# Save Processed Dataset
# ----------------------------------------------------

output_file = PROCESSED_DATA / "processed_transactions.csv"

dataset.to_csv(output_file, index=False)

print("=" * 60)
print("Preprocessing Completed Successfully")
print("=" * 60)
print(f"Processed Dataset Shape : {dataset.shape}")
print(f"Saved To : {output_file}")

print("\nLabel Distribution:")
print(dataset["label"].value_counts())

print("\nFirst Five Rows:")
print(dataset.head())