from pathlib import Path
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from torch_geometric.data import Data

from src.models.gnn_model import GCNModel


# ============================================================
# REPRODUCIBILITY
# ============================================================

SEED = 42

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

torch.backends.cudnn.deterministic = True
torch.backends.cudnn.benchmark = False


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
RESULTS = PROJECT_ROOT / "results" / "models"

RESULTS.mkdir(parents=True, exist_ok=True)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("BASELINE GCN TRAINING")
print("=" * 60)

print(f"Random seed : {SEED}")
print(f"Device      : {device}")

if torch.cuda.is_available():
    print(f"GPU         : {torch.cuda.get_device_name(0)}")

    torch.cuda.reset_peak_memory_stats()


# ============================================================
# LOAD PROCESSED DATA
# ============================================================

print("\nLoading processed transactions...")

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

print(f"Transactions : {len(transactions):,}")


# ============================================================
# LOAD GRAPH
# ============================================================

print("\nLoading transaction graph...")

with open(
    PROCESSED_DATA / "transaction_graph.pkl",
    "rb"
) as f:
    graph = pickle.load(f)

print(f"Graph nodes : {graph.number_of_nodes():,}")
print(f"Graph edges : {graph.number_of_edges():,}")


# ============================================================
# CREATE txId → NODE INDEX MAPPING
# ============================================================

print("\nCreating txId → node index mapping...")

node_ids = list(graph.nodes())

node_to_index = {
    tx_id: index
    for index, tx_id in enumerate(node_ids)
}


# ============================================================
# ALIGN TRANSACTIONS WITH GRAPH
# ============================================================

transactions = transactions[
    transactions["txId"].isin(node_to_index)
].copy()

transactions["node_index"] = transactions["txId"].map(
    node_to_index
)

transactions = transactions.sort_values(
    "node_index"
)


# ============================================================
# EXTRACT FEATURES
# ============================================================

feature_columns = [
    column
    for column in transactions.columns
    if column.startswith("feature_")
]

print(f"\nNumber of features : {len(feature_columns)}")

X = transactions[
    feature_columns
].values.astype(np.float32)

y = transactions[
    "label"
].values.astype(np.int64)


# ============================================================
# CREATE EDGE INDEX
# ============================================================

print("\nConverting graph edges...")

source = []
target = []

for tx1, tx2 in graph.edges():

    if tx1 in node_to_index and tx2 in node_to_index:

        source.append(
            node_to_index[tx1]
        )

        target.append(
            node_to_index[tx2]
        )

edge_index = torch.tensor(
    [source, target],
    dtype=torch.long
)


# ============================================================
# CREATE PYTORCH GEOMETRIC DATA
# ============================================================

x = torch.tensor(
    X,
    dtype=torch.float32
)

y_tensor = torch.tensor(
    y,
    dtype=torch.long
)

data = Data(
    x=x,
    edge_index=edge_index,
    y=y_tensor
)

print("\nPYTORCH GEOMETRIC DATA")
print("-" * 60)

print(
    f"Nodes       : {data.num_nodes:,}"
)

print(
    f"Edges       : {data.num_edges:,}"
)

print(
    f"Features    : {data.num_node_features}"
)


# ============================================================
# LABELLED TRANSACTIONS
# ============================================================

labelled_indices = np.where(
    y != -1
)[0]

labels = y[labelled_indices]

print("\nLabelled nodes:")

print(
    f"Licit       : {(labels == 0).sum():,}"
)

print(
    f"Illicit     : {(labels == 1).sum():,}"
)

print(
    f"Unknown     : {(y == -1).sum():,}"
)


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_idx, temp_idx = train_test_split(
    labelled_indices,
    test_size=0.30,
    random_state=SEED,
    stratify=labels
)

temp_labels = y[temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=SEED,
    stratify=temp_labels
)

print("\nDataset split:")

print(
    f"Train      : {len(train_idx):,}"
)

print(
    f"Validation : {len(val_idx):,}"
)

print(
    f"Test       : {len(test_idx):,}"
)


# ============================================================
# CONVERT INDICES TO TORCH TENSORS
# ============================================================

train_idx = torch.tensor(
    train_idx,
    dtype=torch.long,
    device=device
)

val_idx = torch.tensor(
    val_idx,
    dtype=torch.long,
    device=device
)

test_idx = torch.tensor(
    test_idx,
    dtype=torch.long,
    device=device
)


# ============================================================
# MOVE GRAPH TO DEVICE
# ============================================================

data = data.to(device)


# ============================================================
# CREATE MODEL
# ============================================================

model = GCNModel(
    input_dim=data.num_node_features,
    hidden_dim=64,
    output_dim=2
).to(device)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_labels = data.y[train_idx]

class_counts = torch.bincount(
    train_labels,
    minlength=2
)

class_weights = (
    class_counts.sum()
    / (2 * class_counts.float())
).to(device)

print("\nClass weights:")
print(class_weights)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=5e-4
)


# ============================================================
# TRAINING
# ============================================================

epochs = 100

print("\n" + "=" * 60)
print("TRAINING")
print("=" * 60)

training_start = time.perf_counter()

for epoch in range(1, epochs + 1):

    model.train()

    optimizer.zero_grad()

    output = model(
        data.x,
        data.edge_index
    )

    loss = F.cross_entropy(
        output[train_idx],
        data.y[train_idx],
        weight=class_weights
    )

    loss.backward()

    optimizer.step()

    if epoch == 1 or epoch % 10 == 0:

        model.eval()

        with torch.no_grad():

            val_output = model(
                data.x,
                data.edge_index
            )

            val_pred = val_output[
                val_idx
            ].argmax(dim=1)

            val_accuracy = accuracy_score(
                data.y[val_idx].cpu().numpy(),
                val_pred.cpu().numpy()
            )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {loss.item():.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )


training_time = (
    time.perf_counter()
    - training_start
)


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("BASELINE TEST RESULTS")
print("=" * 60)

model.eval()

if torch.cuda.is_available():
    torch.cuda.synchronize()

inference_start = time.perf_counter()

with torch.no_grad():

    output = model(
        data.x,
        data.edge_index
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )[:, 1]

    predictions = output.argmax(
        dim=1
    )

if torch.cuda.is_available():
    torch.cuda.synchronize()

inference_time = (
    time.perf_counter()
    - inference_start
)


# ============================================================
# TEST PREDICTIONS
# ============================================================

y_true = (
    data.y[test_idx]
    .cpu()
    .numpy()
)

y_pred = (
    predictions[test_idx]
    .cpu()
    .numpy()
)

y_prob = (
    probabilities[test_idx]
    .cpu()
    .numpy()
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    y_true,
    y_pred
)

precision = precision_score(
    y_true,
    y_pred,
    zero_division=0
)

recall = recall_score(
    y_true,
    y_pred,
    zero_division=0
)

f1 = f1_score(
    y_true,
    y_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    y_true,
    y_prob
)


# ============================================================
# RESULTS
# ============================================================

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")

print("\n" + "-" * 60)
print("EFFICIENCY")
print("-" * 60)

print(
    f"Training time : "
    f"{training_time:.4f} seconds"
)

print(
    f"Inference time: "
    f"{inference_time:.4f} seconds"
)

if torch.cuda.is_available():

    peak_memory = (
        torch.cuda.max_memory_allocated()
        / (1024 ** 2)
    )

    print(
        f"Peak GPU memory: "
        f"{peak_memory:.2f} MB"
    )


# ============================================================
# SAVE MODEL
# ============================================================

model_path = (
    RESULTS / "baseline_gcn.pt"
)

torch.save(
    model.state_dict(),
    model_path
)

print("\nModel saved to:")
print(model_path)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_file = (
    RESULTS / "baseline_predictions.csv"
)

prediction_df = pd.DataFrame({
    "y_true": y_true,
    "y_pred": y_pred,
    "y_prob": y_prob
})

prediction_df.to_csv(
    predictions_file,
    index=False
)

print("\nPredictions saved to:")
print(predictions_file)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("BASELINE GCN COMPLETED")
print("=" * 60)