from pathlib import Path
import pickle

import torch

from torch_geometric.data import Data
from torch_geometric.nn import global_mean_pool

from src.ace.adaptive_context import extract_adaptive_subgraph
from src.models.gnn_model import GCNModel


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

MODEL_PATH = (
    PROJECT_ROOT
    / "results"
    / "models"
    / "baseline_gcn.pt"
)


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph():

    with open(GRAPH_PATH, "rb") as f:
        return pickle.load(f)


# ============================================================
# LOAD BASELINE GCN
# ============================================================

def load_model(device):

    model = GCNModel(
        input_dim=165,
        hidden_dim=64,
        output_dim=2
    ).to(device)

    model.load_state_dict(
        torch.load(
            MODEL_PATH,
            map_location=device
        )
    )

    model.eval()

    return model


# ============================================================
# CONVERT SUBGRAPH TO PYTORCH GEOMETRIC
# ============================================================

def subgraph_to_pyg(subgraph):

    nodes = list(subgraph.nodes())

    node_to_index = {
        node: index
        for index, node in enumerate(nodes)
    }

    # --------------------------------------------------------
    # Features
    # --------------------------------------------------------

    feature_columns = [
        f"feature_{i}"
        for i in range(1, 166)
    ]

    features = []

    for node in nodes:

        attributes = subgraph.nodes[node]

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

    for source_node, target_node in subgraph.edges():

        source.append(
            node_to_index[source_node]
        )

        target.append(
            node_to_index[target_node]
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

    return (
        Data(
            x=x,
            edge_index=edge_index
        ),
        node_to_index
    )


# ============================================================
# ACE-GNN PREDICTION
# ============================================================

def predict_transaction(
    graph,
    model,
    node_id,
    top_k=10,
    device="cpu"
):
    """
    Generate an ACE-GNN prediction for one transaction.

    Returns:
        prediction
        probability
        complexity
        hops
        subgraph_size
    """

    # --------------------------------------------------------
    # ACE
    # --------------------------------------------------------

    subgraph, complexity, hops = (
        extract_adaptive_subgraph(
            graph,
            node_id,
            top_k=top_k
        )
    )

    # --------------------------------------------------------
    # Convert to PyG
    # --------------------------------------------------------

    data, node_to_index = (
        subgraph_to_pyg(
            subgraph
        )
    )

    data = data.to(device)

    # --------------------------------------------------------
    # Central transaction index
    # --------------------------------------------------------

    central_index = node_to_index[
        node_id
    ]

    # --------------------------------------------------------
    # GNN inference
    # --------------------------------------------------------

    with torch.no_grad():

        output = model(
            data.x,
            data.edge_index
        )

        probabilities = torch.softmax(
            output,
            dim=1
        )

        fraud_probability = (
            probabilities[
                central_index,
                1
            ].item()
        )

        prediction = (
            1
            if fraud_probability >= 0.5
            else 0
        )

    return {
        "prediction": prediction,
        "fraud_probability": fraud_probability,
        "complexity": complexity,
        "hops": hops,
        "subgraph_nodes": data.num_nodes,
        "subgraph_edges": data.num_edges,
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ACE-GNN SINGLE TRANSACTION TEST")
    print("=" * 60)

    device = torch.device(
        "cuda"
        if torch.cuda.is_available()
        else "cpu"
    )

    print(f"Device : {device}")

    graph = load_graph()

    model = load_model(
        device
    )

    # --------------------------------------------------------
    # Find a labelled transaction
    # --------------------------------------------------------

    labelled_node = None

    for node in graph.nodes():

        label = graph.nodes[node].get(
            "label",
            -1
        )

        if label in (0, 1):

            labelled_node = node
            break

    if labelled_node is None:

        raise RuntimeError(
            "No labelled transaction found."
        )

    actual_label = graph.nodes[
        labelled_node
    ]["label"]

    print(
        f"\nTransaction : "
        f"{labelled_node}"
    )

    print(
        f"Actual label : "
        f"{actual_label}"
    )

    # --------------------------------------------------------
    # Prediction
    # --------------------------------------------------------

    result = predict_transaction(
        graph,
        model,
        labelled_node,
        top_k=10,
        device=device
    )

    # --------------------------------------------------------
    # Results
    # --------------------------------------------------------

    print("\nRESULT")
    print("-" * 60)

    print(
        f"Prediction        : "
        f"{result['prediction']}"
    )

    print(
        f"Fraud probability : "
        f"{result['fraud_probability']:.4f}"
    )

    print(
        f"Complexity        : "
        f"{result['complexity']:.4f}"
    )

    print(
        f"Selected hops     : "
        f"{result['hops']}"
    )

    print(
        f"Subgraph nodes    : "
        f"{result['subgraph_nodes']}"
    )

    print(
        f"Subgraph edges    : "
        f"{result['subgraph_edges']}"
    )

    print("\n" + "=" * 60)
    print("ACE-GNN SINGLE TRANSACTION TEST COMPLETE")
    print("=" * 60)