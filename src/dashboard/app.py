from pathlib import Path
import pickle

import torch

from src.models.ace_gnn import (
    load_model,
    predict_transaction,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transaction_graph.pkl"
)


# ============================================================
# DEVICE
# ============================================================

device = torch.device(
    "cuda"
    if torch.cuda.is_available()
    else "cpu"
)


# ============================================================
# LOAD GRAPH
# ============================================================

def load_graph():
    """
    Load the processed transaction graph.
    """

    with open(GRAPH_PATH, "rb") as f:
        graph = pickle.load(f)

    return graph


# ============================================================
# LOAD SYSTEM
# ============================================================

def load_system():
    """
    Load the transaction graph and trained model.
    """

    print("Loading transaction graph...")

    graph = load_graph()

    print(
        f"Graph loaded: "
        f"{graph.number_of_nodes():,} nodes, "
        f"{graph.number_of_edges():,} edges"
    )

    print("Loading ACE-GNN model...")

    model = load_model(device)

    print(
        f"Model loaded on {device}"
    )

    return graph, model


# ============================================================
# TRANSACTION PREDICTION
# ============================================================

def predict(
    graph,
    model,
    transaction_id,
):
    """
    Predict whether a transaction is fraudulent.
    """

    if transaction_id not in graph:
        raise ValueError(
            f"Transaction {transaction_id} "
            f"does not exist in the graph."
        )

    result = predict_transaction(
        graph=graph,
        model=model,
        node_id=transaction_id,
        top_k=10,
        device=device,
    )

    return result


# ============================================================
# TRANSACTION INFORMATION
# ============================================================

def get_transaction_info(
    graph,
    transaction_id,
):
    """
    Retrieve raw graph information for a transaction.
    """

    if transaction_id not in graph:
        raise ValueError(
            f"Transaction {transaction_id} "
            f"does not exist in the graph."
        )

    node_data = graph.nodes[
        transaction_id
    ]

    return {
        "transaction_id": transaction_id,
        "label": node_data.get(
            "label",
            -1
        ),
        "time_step": node_data.get(
            "time_step",
            -1
        ),
        "degree": graph.degree(
            transaction_id
        ),
    }


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ACE-GNN BACKEND TEST")
    print("=" * 60)

    graph, model = load_system()

    # Use a known transaction from the graph
    transaction_id = list(
        graph.nodes()
    )[0]

    print(
        f"\nTesting transaction: "
        f"{transaction_id}"
    )

    info = get_transaction_info(
        graph,
        transaction_id
    )

    print("\nTRANSACTION INFORMATION")
    print("-" * 60)

    for key, value in info.items():
        print(
            f"{key:<20}: {value}"
        )

    result = predict(
        graph,
        model,
        transaction_id
    )

    print("\nPREDICTION")
    print("-" * 60)

    prediction_text = (
        "FRAUD"
        if result["prediction"] == 1
        else "LICIT"
    )

    print(
        f"Prediction        : "
        f"{prediction_text}"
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
    print("BACKEND TEST COMPLETED SUCCESSFULLY")
    print("=" * 60)