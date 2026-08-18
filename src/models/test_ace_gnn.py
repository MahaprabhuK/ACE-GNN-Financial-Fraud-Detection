from pathlib import Path
import pickle

import torch
from torch_geometric.data import Data

from src.ace.adaptive_context import extract_adaptive_subgraph


# ============================================================
# PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transaction_graph.pkl"
)


# ============================================================
# LOAD GRAPH
# ============================================================

with open(GRAPH_PATH, "rb") as f:
    graph = pickle.load(f)


# ============================================================
# SELECT TRANSACTION
# ============================================================

node_id = list(graph.nodes())[0]

print("=" * 60)
print("ACE → PYTORCH GEOMETRIC TEST")
print("=" * 60)

print(f"Transaction : {node_id}")


# ============================================================
# EXTRACT ADAPTIVE SUBGRAPH
# ============================================================

subgraph, complexity, hops = extract_adaptive_subgraph(
    graph,
    node_id,
    top_k=10
)

print(f"Complexity  : {complexity:.4f}")
print(f"Hops        : {hops}")
print(
    f"Subgraph nodes : "
    f"{subgraph.number_of_nodes()}"
)
print(
    f"Subgraph edges : "
    f"{subgraph.number_of_edges()}"
)


# ============================================================
# CREATE NODE MAPPING
# ============================================================

subgraph_nodes = list(
    subgraph.nodes()
)

node_to_index = {
    node: index
    for index, node in enumerate(subgraph_nodes)
}


# ============================================================
# EXTRACT FEATURES
# ============================================================

feature_columns = [
    f"feature_{i}"
    for i in range(1, 166)
]


features = []

for node in subgraph_nodes:

    node_attributes = subgraph.nodes[node]

    features.append([
        float(node_attributes[column])
        for column in feature_columns
    ])


x = torch.tensor(
    features,
    dtype=torch.float32
)


# ============================================================
# CREATE EDGE INDEX
# ============================================================

source = []
target = []

for source_node, target_node in subgraph.edges():

    source.append(
        node_to_index[source_node]
    )

    target.append(
        node_to_index[target_node]
    )


edge_index = torch.tensor(
    [source, target],
    dtype=torch.long
)


# ============================================================
# CREATE DATA OBJECT
# ============================================================

data = Data(
    x=x,
    edge_index=edge_index
)


# ============================================================
# CENTRAL TRANSACTION
# ============================================================

central_index = node_to_index[node_id]

central_label = subgraph.nodes[node_id].get(
    "label",
    -1
)


# ============================================================
# RESULTS
# ============================================================

print("\nPYTORCH GEOMETRIC DATA")
print("-" * 60)

print(
    f"Nodes       : {data.num_nodes}"
)

print(
    f"Edges       : {data.num_edges}"
)

print(
    f"Features    : {data.num_node_features}"
)

print(
    f"Central node index : "
    f"{central_index}"
)

print(
    f"Central node label : "
    f"{central_label}"
)

print(
    f"Feature tensor shape : "
    f"{tuple(data.x.shape)}"
)

print(
    f"Edge tensor shape : "
    f"{tuple(data.edge_index.shape)}"
)


# ============================================================
# VALIDATION
# ============================================================

assert data.num_node_features == 165

assert central_index >= 0

assert central_index < data.num_nodes

assert data.x.shape == (
    data.num_nodes,
    165
)

print("\n" + "=" * 60)
print("ACE → PyG CONVERSION SUCCESSFUL")
print("=" * 60)