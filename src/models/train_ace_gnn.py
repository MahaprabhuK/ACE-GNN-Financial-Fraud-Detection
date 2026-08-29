from pathlib import Path
import pickle
import random
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
)

from torch_geometric.data import Data
from torch_geometric.loader import DataLoader

from src.ace.adaptive_context import extract_adaptive_subgraph
from src.evaluation.data_split import create_splits
from src.models.gnn_model import GCNModel


# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42

BATCH_SIZE = 64
EPOCHS = 100

# First pipeline test.
# Change to None only after this run succeeds.
TRAIN_LIMIT = None

TOP_K = 10


# ============================================================
# REPRODUCIBILITY
# ============================================================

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

RESULTS.mkdir(
    parents=True,
    exist_ok=True
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("=" * 60)
print("ACE-GNN TRAINING")
print("=" * 60)

print(f"Random seed : {SEED}")
print(f"Device      : {device}")

if torch.cuda.is_available():

    print(
        f"GPU         : "
        f"{torch.cuda.get_device_name(0)}"
    )

    torch.cuda.reset_peak_memory_stats()


# ============================================================
# LOAD TRANSACTIONS
# ============================================================

print("\nLoading processed transactions...")

transactions = pd.read_csv(
    PROCESSED_DATA / "processed_transactions.csv"
)

print(
    f"Transactions : "
    f"{len(transactions):,}"
)


# ============================================================
# LOAD GRAPH
# ============================================================

print("\nLoading transaction graph...")

with open(
    PROCESSED_DATA / "transaction_graph.pkl",
    "rb"
) as f:

    graph = pickle.load(f)

print(
    f"Graph nodes : "
    f"{graph.number_of_nodes():,}"
)

print(
    f"Graph edges : "
    f"{graph.number_of_edges():,}"
)


# ============================================================
# NODE MAPPING
# ============================================================

node_ids = list(graph.nodes())

node_to_index = {
    node_id: index
    for index, node_id in enumerate(node_ids)
}


# ============================================================
# ALIGN TRANSACTIONS
# ============================================================

transactions = transactions[
    transactions["txId"].isin(node_to_index)
].copy()

transactions["node_index"] = (
    transactions["txId"].map(node_to_index)
)

transactions = transactions.sort_values(
    "node_index"
).reset_index(drop=True)


# ============================================================
# LABELS
# ============================================================

labels = transactions[
    "label"
].values.astype(np.int64)


# ============================================================
# FIXED SPLIT
# ============================================================

train_idx, val_idx, test_idx = create_splits(
    labels
)

print("\nDataset split:")

print(
    f"Train      : "
    f"{len(train_idx):,}"
)

print(
    f"Validation : "
    f"{len(val_idx):,}"
)

print(
    f"Test       : "
    f"{len(test_idx):,}"
)


# ============================================================
# LIMIT TRAINING DATA FOR FIRST TEST
# ============================================================

if TRAIN_LIMIT is not None:

    train_idx = train_idx[:TRAIN_LIMIT]

    print("\nFIRST TEST MODE")

    print(
        f"Training samples used : "
        f"{len(train_idx):,}"
    )


# ============================================================
# FEATURE COLUMNS
# ============================================================

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]


# ============================================================
# SUBGRAPH â†’ PYTORCH GEOMETRIC
# ============================================================

def subgraph_to_pyg(
    subgraph,
    central_node
):

    nodes = list(
        subgraph.nodes()
    )

    node_to_local_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    # --------------------------------------------------------
    # Node features
    # --------------------------------------------------------

    features = []

    for node in nodes:

        attributes = (
            subgraph.nodes[node]
        )

        features.append([
            float(attributes[column])
            for column in feature_columns
        ])

    x = torch.tensor(
        features,
        dtype=torch.float32
    )

    # --------------------------------------------------------
    # Edges
    # --------------------------------------------------------

    source = []
    target = []

    for source_node, target_node in (
        subgraph.edges()
    ):

        source.append(
            node_to_local_index[source_node]
        )

        target.append(
            node_to_local_index[target_node]
        )

    if source:

        edge_index = torch.tensor(
            [source, target],
            dtype=torch.long
        )

    else:

        edge_index = torch.empty(
            (2, 0),
            dtype=torch.long
        )

    # --------------------------------------------------------
    # Central node
    # --------------------------------------------------------

    central_index = node_to_local_index[
        central_node
    ]

    data = Data(
        x=x,
        edge_index=edge_index,

        # PyG will automatically offset this
        # when batching graphs.
        central_index=torch.tensor(
            central_index,
            dtype=torch.long
        )
    )

    return data


# ============================================================
# BUILD ADAPTIVE DATASET
# ============================================================

def build_dataset(indices, name):

    print("\n" + "-" * 60)

    print(
        f"Building {name} adaptive dataset..."
    )

    print("-" * 60)

    dataset = []

    start_time = time.perf_counter()

    for count, index in enumerate(
        indices,
        start=1
    ):

        node_id = int(
            transactions.iloc[index]["txId"]
        )

        # ----------------------------------------------------
        # ACE
        # ----------------------------------------------------

        subgraph, complexity, hops = (
            extract_adaptive_subgraph(
                graph,
                node_id,
                top_k=TOP_K
            )
        )

        # ----------------------------------------------------
        # Convert to PyG
        # ----------------------------------------------------

        data = subgraph_to_pyg(
            subgraph,
            node_id
        )

        # ----------------------------------------------------
        # Metadata
        # ----------------------------------------------------

        data.transaction_id = node_id

        data.complexity = float(
            complexity
        )

        data.hops = int(
            hops
        )

        data.y = torch.tensor(
            [int(labels[index])],
            dtype=torch.long
        )

        dataset.append(data)

        # ----------------------------------------------------
        # Progress
        # ----------------------------------------------------

        if count % 100 == 0:

            elapsed = (
                time.perf_counter()
                - start_time
            )

            print(
                f"Processed "
                f"{count:,} / "
                f"{len(indices):,} | "
                f"Time: "
                f"{elapsed:.2f}s"
            )

    total_time = (
        time.perf_counter()
        - start_time
    )

    print(
        f"\n{name} dataset ready."
    )

    print(
        f"Samples : "
        f"{len(dataset):,}"
    )

    print(
        f"Time    : "
        f"{total_time:.2f} seconds"
    )

    return dataset


# ============================================================
# BUILD DATASETS
# ============================================================

train_dataset = build_dataset(
    train_idx,
    "TRAIN"
)

val_dataset = build_dataset(
    val_idx,
    "VALIDATION"
)

test_dataset = build_dataset(
    test_idx,
    "TEST"
)


# ============================================================
# DATALOADERS
# ============================================================

train_loader = DataLoader(
    train_dataset,
    batch_size=BATCH_SIZE,
    shuffle=True
)

val_loader = DataLoader(
    val_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)

test_loader = DataLoader(
    test_dataset,
    batch_size=BATCH_SIZE,
    shuffle=False
)


# ============================================================
# MODEL
# ============================================================

model = GCNModel(
    input_dim=165,
    hidden_dim=64,
    output_dim=2
).to(device)


# ============================================================
# CLASS WEIGHTS
# ============================================================

train_labels = labels[
    train_idx
]

class_counts = np.bincount(
    train_labels,
    minlength=2
)

class_weights = (
    class_counts.sum()
    / (2 * class_counts)
)

class_weights = torch.tensor(
    class_weights,
    dtype=torch.float32,
    device=device
)

print("\nClass weights:")

print(
    class_weights
)


# ============================================================
# OPTIMIZER
# ============================================================

optimizer = torch.optim.Adam(
    model.parameters(),
    lr=0.01,
    weight_decay=5e-4
)


# ============================================================
# CENTRAL INDEX
# ============================================================

def get_global_central_indices(batch):
    """
    PyTorch Geometric automatically offsets
    central_index when graphs are batched.

    Therefore we MUST NOT add batch.ptr
    manually.
    """

    return batch.central_index.view(-1)


# ============================================================
# TRAIN ONE EPOCH
# ============================================================

def train_epoch():

    model.train()

    total_loss = 0.0
    total_correct = 0
    total_samples = 0

    for batch in train_loader:

        batch = batch.to(device)

        optimizer.zero_grad()

        output = model(
            batch.x,
            batch.edge_index
        )

        # ----------------------------------------------------
        # Select only the central transaction from
        # every graph in the batch.
        # ----------------------------------------------------

        central_indices = (
            get_global_central_indices(
                batch
            )
        )

        central_output = output[
            central_indices
        ]

        target = batch.y.view(-1)

        loss = F.cross_entropy(
            central_output,
            target,
            weight=class_weights
        )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item()
            * target.size(0)
        )

        predictions = (
            central_output.argmax(
                dim=1
            )
        )

        total_correct += (
            predictions == target
        ).sum().item()

        total_samples += (
            target.size(0)
        )

    return (
        total_loss / total_samples,
        total_correct / total_samples
    )


# ============================================================
# EVALUATION
# ============================================================

def evaluate(loader):

    model.eval()

    y_true = []
    y_pred = []
    y_prob = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(device)

            output = model(
                batch.x,
                batch.edge_index
            )

            central_indices = (
                get_global_central_indices(
                    batch
                )
            )

            central_output = output[
                central_indices
            ]

            probabilities = torch.softmax(
                central_output,
                dim=1
            )

            predictions = (
                central_output.argmax(
                    dim=1
                )
            )

            y_true.extend(
                batch.y.view(-1)
                .cpu()
                .numpy()
            )

            y_pred.extend(
                predictions
                .cpu()
                .numpy()
            )

            y_prob.extend(
                probabilities[:, 1]
                .cpu()
                .numpy()
            )

    return (
        np.array(y_true),
        np.array(y_pred),
        np.array(y_prob)
    )


# ============================================================
# TRAINING
# ============================================================

print("\n" + "=" * 60)
print("GNN TRAINING")
print("=" * 60)

training_start = time.perf_counter()

for epoch in range(
    1,
    EPOCHS + 1
):

    loss, train_accuracy = (
        train_epoch()
    )

    val_true, val_pred, val_prob = (
        evaluate(val_loader)
    )

    val_accuracy = accuracy_score(
        val_true,
        val_pred
    )

    print(
        f"Epoch {epoch:03d} | "
        f"Loss: {loss:.4f} | "
        f"Train Acc: {train_accuracy:.4f} | "
        f"Val Acc: {val_accuracy:.4f}"
    )


training_time = (
    time.perf_counter()
    - training_start
)


# ============================================================
# TEST
# ============================================================

print("\n" + "=" * 60)
print("ACE-GNN TEST RESULTS")
print("=" * 60)

if torch.cuda.is_available():
    torch.cuda.synchronize()

inference_start = time.perf_counter()

test_true, test_pred, test_prob = (
    evaluate(test_loader)
)

if torch.cuda.is_available():
    torch.cuda.synchronize()

inference_time = (
    time.perf_counter()
    - inference_start
)


# ============================================================
# METRICS
# ============================================================

accuracy = accuracy_score(
    test_true,
    test_pred
)

precision = precision_score(
    test_true,
    test_pred,
    zero_division=0
)

recall = recall_score(
    test_true,
    test_pred,
    zero_division=0
)

f1 = f1_score(
    test_true,
    test_pred,
    zero_division=0
)

roc_auc = roc_auc_score(
    test_true,
    test_prob
)


print(
    f"Accuracy  : {accuracy:.4f}"
)

print(
    f"Precision : {precision:.4f}"
)

print(
    f"Recall    : {recall:.4f}"
)

print(
    f"F1 Score  : {f1:.4f}"
)

print(
    f"ROC-AUC   : {roc_auc:.4f}"
)


# ============================================================
# EFFICIENCY
# ============================================================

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
    RESULTS / "ace_gnn.pt"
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

prediction_path = (
    RESULTS
    / "ace_gnn_predictions.csv"
)

prediction_df = pd.DataFrame({
    "y_true": test_true,
    "y_pred": test_pred,
    "y_prob": test_prob
})

prediction_df.to_csv(
    prediction_path,
    index=False
)

print("\nPredictions saved to:")
print(prediction_path)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("ACE-GNN TRAINING COMPLETED")
print("=" * 60)