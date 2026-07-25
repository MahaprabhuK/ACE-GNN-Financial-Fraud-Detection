from pathlib import Path
import pickle
import networkx as nx

# ----------------------------------------------------
# Project Paths
# ----------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

GRAPH_PATH = (
    PROJECT_ROOT
    / "data"
    / "processed"
    / "transaction_graph.pkl"
)

# ----------------------------------------------------
# Load Graph
# ----------------------------------------------------

def load_graph():
    with open(GRAPH_PATH, "rb") as f:
        graph = pickle.load(f)

    return graph


# ----------------------------------------------------
# Adaptive Context Extraction
# ----------------------------------------------------

def get_neighbors(graph, node_id, hops=2):
    """
    Returns all unique neighbors within the specified
    number of hops.
    """

    visited = {node_id}
    frontier = {node_id}

    for _ in range(hops):

        next_frontier = set()

        for node in frontier:

            successors = set(graph.successors(node))
            predecessors = set(graph.predecessors(node))

            neighbors = successors | predecessors

            next_frontier.update(neighbors)

        next_frontier -= visited

        visited.update(next_frontier)

        frontier = next_frontier

    visited.remove(node_id)

    return list(visited)

def score_neighbors(graph, neighbors):
    """
    Assign a score to each neighbor based on its graph degree.
    Higher degree = higher importance.
    """

    scores = {}

    for node in neighbors:
        scores[node] = graph.degree(node)

    return scores

def extract_subgraph(graph, node_id, hops=2, top_k=10):
    """
    Extract an adaptive subgraph around a node.
    """

    # Step 1: Get neighbors
    neighbors = get_neighbors(graph, node_id, hops)

    # Step 2: Score neighbors
    scores = score_neighbors(graph, neighbors)

    # Step 3: Select Top-K
    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    selected_nodes = [node_id]

    for node, _ in ranked[:top_k]:
        selected_nodes.append(node)

    # Step 4: Build induced subgraph
    subgraph = graph.subgraph(selected_nodes).copy()

    return subgraph

# ----------------------------------------------------
# Test
# ----------------------------------------------------

if __name__ == "__main__":

    G = load_graph()

    print("=" * 60)
    print("Transaction Graph Loaded")
    print("=" * 60)

    print(f"Nodes : {G.number_of_nodes():,}")
    print(f"Edges : {G.number_of_edges():,}")

    # ------------------------------------------------

    sample_node = list(G.nodes())[0]

    subgraph = extract_subgraph(
        G,
        sample_node,
        hops=2,
        top_k=5
    )

    print("\nAdaptive Subgraph")

    print(f"Nodes : {subgraph.number_of_nodes()}")
    print(f"Edges : {subgraph.number_of_edges()}")

    print("\nNodes")

    print(list(subgraph.nodes()))