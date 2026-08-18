from pathlib import Path
import pickle

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

from torch_geometric.data import Data

from gnn_model import GCNModel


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

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("=" * 60)
print("BASELINE GCN TRAINING")
print("=" * 60)
print(f"Device : {device}")

if torch.cuda.is_available():
    print(f"GPU    : {torch.cuda.get_device_name(0)}")


# ============================================================
# LOAD DATA
# ============================================================

print("\nLoading processed transactions...")

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

print(f"Transactions : {len(transactions):,}")


print("\nLoading transaction graph...")

with open(
    PROCESSED_DATA / "transaction_graph.pkl",
    "rb"
) as f:
    graph = pickle.load(f)

print(f"Graph nodes : {graph.number_of_nodes():,}")
print(f"Graph edges : {graph.number_of_edges():,}")


# ============================================================
# CREATE NODE MAPPING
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

transactions["node_index"] = transactions["txId"].map(node_to_index)

transactions = transactions.sort_values("node_index")


# ============================================================
# EXTRACT FEATURES
# ============================================================

feature_columns = [
    column
    for column in transactions.columns
    if column.startswith("feature_")
]

print(f"\nNumber of features : {len(feature_columns)}")

X = transactions[feature_columns].values.astype(np.float32)

y = transactions["label"].values.astype(np.int64)

node_indices = transactions["node_index"].values


# ============================================================
# CREATE EDGE INDEX
# ============================================================

print("\nConverting graph edges...")

source = []
target = []

for tx1, tx2 in graph.edges():

    if tx1 in node_to_index and tx2 in node_to_index:

        source.append(node_to_index[tx1])
        target.append(node_to_index[tx2])

edge_index = torch.tensor(
    [source, target],
    dtype=torch.long
)


# ============================================================
# CREATE PYTORCH GEOMETRIC DATA
# ============================================================

x = torch.tensor(X, dtype=torch.float)

y_tensor = torch.tensor(y, dtype=torch.long)

data = Data(
    x=x,
    edge_index=edge_index,
    y=y_tensor
)

print("\nPyG DATA")
print("-" * 60)
print(f"Nodes       : {data.num_nodes:,}")
print(f"Edges       : {data.num_edges:,}")
print(f"Features    : {data.num_node_features}")


# ============================================================
# LABELLED NODES ONLY
# ============================================================

labelled_indices = np.where(y != -1)[0]

labels = y[labelled_indices]

print("\nLabelled nodes:")
print(f"Licit       : {(labels == 0).sum():,}")
print(f"Illicit     : {(labels == 1).sum():,}")
print(f"Unknown     : {(y == -1).sum():,}")


# ============================================================
# TRAIN / VALIDATION / TEST SPLIT
# ============================================================

train_idx, temp_idx = train_test_split(
    labelled_indices,
    test_size=0.30,
    random_state=42,
    stratify=labels
)

temp_labels = y[temp_idx]

val_idx, test_idx = train_test_split(
    temp_idx,
    test_size=0.50,
    random_state=42,
    stratify=temp_labels
)

print("\nDataset split:")
print(f"Train      : {len(train_idx):,}")
print(f"Validation : {len(val_idx):,}")
print(f"Test       : {len(test_idx):,}")


# ============================================================
# MOVE DATA TO GPU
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

class_counts = torch.bincount(train_labels)

class_weights = (
    class_counts.sum() /
    (2 * class_counts.float())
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

            val_pred = val_output[val_idx].argmax(dim=1)

            val_accuracy = accuracy_score(
                data.y[val_idx].cpu(),
                val_pred.cpu()
            )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {loss.item():.4f} | "
            f"Val Accuracy: {val_accuracy:.4f}"
        )


# ============================================================
# FINAL TEST EVALUATION
# ============================================================

print("\n" + "=" * 60)
print("BASELINE TEST RESULTS")
print("=" * 60)

model.eval()

with torch.no_grad():

    output = model(
        data.x,
        data.edge_index
    )

    probabilities = torch.softmax(
        output,
        dim=1
    )[:, 1]

    predictions = output.argmax(dim=1)


y_true = data.y[test_idx].cpu().numpy()

y_pred = predictions[test_idx].cpu().numpy()

y_prob = probabilities[test_idx].cpu().numpy()


accuracy = accuracy_score(y_true, y_pred)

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

print(f"Accuracy  : {accuracy:.4f}")
print(f"Precision : {precision:.4f}")
print(f"Recall    : {recall:.4f}")
print(f"F1 Score  : {f1:.4f}")
print(f"ROC-AUC   : {roc_auc:.4f}")


# ============================================================
# SAVE MODEL
# ============================================================

model_path = RESULTS / "baseline_gcn.pt"

torch.save(
    model.state_dict(),
    model_path
)

print(f"\nModel saved to:")
print(model_path)


# ============================================================
# SAVE PREDICTIONS
# ============================================================

predictions_file = RESULTS / "baseline_predictions.csv"

prediction_df = pd.DataFrame({
    "y_true": y_true,
    "y_pred": y_pred,
    "y_prob": y_prob
})

prediction_df.to_csv(
    predictions_file,
    index=False
)

print("Predictions saved to:")
print(predictions_file)

print("\nBaseline GCN training completed.")