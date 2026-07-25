from pathlib import Path
import networkx as nx
import pandas as pd
import pickle

# ----------------------------------------------------
# Project Paths
# ----------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

RAW_DATA = PROJECT_ROOT / "data" / "raw"
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"

# ----------------------------------------------------
# Load Data
# ----------------------------------------------------

print("Loading processed dataset...")

transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
edges = pd.read_csv(RAW_DATA / "elliptic_txs_edgelist.csv")

print("Datasets loaded successfully.\n")

# ----------------------------------------------------
# Build Directed Graph
# ----------------------------------------------------

print("Building transaction graph...")

G = nx.from_pandas_edgelist(
    edges,
    source="txId1",
    target="txId2",
    create_using=nx.DiGraph()
)

# ----------------------------------------------------
# Add Node Attributes
# ----------------------------------------------------

attributes = (
    transactions
    .set_index("txId")
    .to_dict("index")
)

nx.set_node_attributes(G, attributes)

print("Node attributes added.\n")

# ----------------------------------------------------
# Graph Statistics
# ----------------------------------------------------

num_nodes = G.number_of_nodes()
num_edges = G.number_of_edges()

avg_degree = sum(dict(G.degree()).values()) / num_nodes
density = nx.density(G)

weak_components = nx.number_weakly_connected_components(G)

print("=" * 60)
print("GRAPH SUMMARY")
print("=" * 60)

print(f"Nodes               : {num_nodes:,}")
print(f"Edges               : {num_edges:,}")
print(f"Average Degree      : {avg_degree:.2f}")
print(f"Graph Density       : {density:.8f}")
print(f"Weak Components     : {weak_components}")

# ----------------------------------------------------
# Save Graph
# ----------------------------------------------------

graph_path = PROCESSED_DATA / "transaction_graph.pkl"

with open(graph_path, "wb") as f:
    pickle.dump(G, f)

print("\nGraph saved successfully.")
print(f"Location : {graph_path}")