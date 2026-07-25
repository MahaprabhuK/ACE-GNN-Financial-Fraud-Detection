from pathlib import Path
import pandas as pd

# Project root directory
project_root = Path(__file__).resolve().parents[2]

# Data directory
data_dir = project_root / "data" / "raw"

print("Project Root:", project_root)
print("Data Directory:", data_dir)

# Dataset file paths
classes_file = data_dir / "elliptic_txs_classes.csv"
features_file = data_dir / "elliptic_txs_features.csv"
edgelist_file = data_dir / "elliptic_txs_edgelist.csv"

# Load datasets
classes = pd.read_csv(classes_file)
features = pd.read_csv(features_file, header=None)
edgelist = pd.read_csv(edgelist_file)

# Display information
print("=" * 60)
print("CLASSES DATASET")
print("=" * 60)
print(classes.head())
print("\nShape:", classes.shape)
print("\nMissing Values:\n", classes.isnull().sum())

print("\n" + "=" * 60)
print("FEATURES DATASET")
print("=" * 60)
print(features.head())
print("\nShape:", features.shape)
print("\nMissing Values:\n", features.isnull().sum().sum())

print("\n" + "=" * 60)
print("EDGELIST DATASET")
print("=" * 60)
print(edgelist.head())
print("\nShape:", edgelist.shape)
print("\nMissing Values:\n", edgelist.isnull().sum())