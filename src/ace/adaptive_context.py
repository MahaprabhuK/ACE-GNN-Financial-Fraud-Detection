from pathlib import Path
import pickle
import networkx as nx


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
# LOAD GRAPH
# ============================================================

def load_graph():
    with open(GRAPH_PATH, "rb") as f:
        return pickle.load(f)


# ============================================================
# CALIBRATED WEIGHTS
#
# Fitted by src/evaluation/calibrate_ace.py via logistic
# regression against illicitness on 15k labelled nodes,
# magnitude-normalised (results/metrics/ace_calibration.json).
#
# Note the fitted SIGNS: degree (-) and density (-) correlate
# negatively with fraud — illicit activity concentrates in
# low-degree periphery. Complexity therefore routes context
# depth; it does not score fraud risk itself.
# ============================================================

ACE_WEIGHTS = {
    "degree": 0.7665,
    "density": 0.2237,
    "time": 0.0098,
}


# ============================================================
# NODE COMPLEXITY
# ============================================================

def calculate_complexity(graph, node_id):
    """
    Calculate a structural complexity score for a transaction.

    The score currently uses:
        1. Node degree
        2. Local neighbourhood density
        3. Temporal activity

    This is an initial ACE implementation.
    """

    degree = graph.degree(node_id)

    # --------------------------------------------------------
    # Local neighbourhood
    # --------------------------------------------------------

    neighbours = set()

    neighbours.update(graph.successors(node_id))
    neighbours.update(graph.predecessors(node_id))

    local_degree = len(neighbours)

    if local_degree > 1:

        local_graph = graph.subgraph(neighbours)

        density = nx.density(
            local_graph.to_undirected()
        )

    else:

        density = 0.0

    # --------------------------------------------------------
    # Time information
    # --------------------------------------------------------

    node_data = graph.nodes[node_id]

    time_step = node_data.get(
        "time_step",
        0
    )

    # --------------------------------------------------------
    # Structural complexity
    # --------------------------------------------------------

    # Degree contribution
    degree_score = min(
        degree / 10.0,
        1.0
    )

    # Density already lies between 0 and 1
    density_score = density

    # Time contribution is deliberately small.
    # It represents temporal context rather than
    # claiming that later transactions are inherently
    # more complex.
    time_score = min(
        time_step / 49.0,
        1.0
    )

    complexity = (
        ACE_WEIGHTS["degree"] * degree_score
        + ACE_WEIGHTS["density"] * density_score
        + ACE_WEIGHTS["time"] * time_score
    )

    return complexity


# ============================================================
# ADAPTIVE HOP SELECTION
# ============================================================

def select_hops(complexity):
    """
    Select context depth according to complexity.

    Low complexity    -> 1 hop
    Medium complexity -> 2 hops
    High complexity   -> 3 hops
    """

    if complexity < 0.30:
        return 1

    elif complexity < 0.60:
        return 2

    else:
        return 3


# ============================================================
# GET NEIGHBOURS
# ============================================================

def get_neighbors(graph, node_id, hops):
    """
    Return unique neighbours within the requested
    number of hops.
    """

    visited = {node_id}
    frontier = {node_id}

    for _ in range(hops):

        next_frontier = set()

        for node in frontier:

            successors = set(
                graph.successors(node)
            )

            predecessors = set(
                graph.predecessors(node)
            )

            neighbours = (
                successors | predecessors
            )

            next_frontier.update(
                neighbours
            )

        next_frontier -= visited

        visited.update(
            next_frontier
        )

        frontier = next_frontier

    visited.remove(node_id)

    return list(visited)


# ============================================================
# SCORE NEIGHBOURS
# ============================================================

def score_neighbors(graph, neighbours):
    """
    Score neighbours using graph degree.
    """

    scores = {}

    for node in neighbours:

        scores[node] = graph.degree(node)

    return scores


# ============================================================
# ADAPTIVE SUBGRAPH
# ============================================================

def extract_adaptive_subgraph(
    graph,
    node_id,
    top_k=10
):
    """
    Extract a transaction-specific adaptive subgraph.

    Steps:
        1. Calculate complexity
        2. Select hop depth
        3. Find neighbours
        4. Rank neighbours
        5. Select top-k
        6. Build induced subgraph
    """

    # --------------------------------------------------------
    # Step 1: Complexity
    # --------------------------------------------------------

    complexity = calculate_complexity(
        graph,
        node_id
    )

    # --------------------------------------------------------
    # Step 2: Adaptive hop selection
    # --------------------------------------------------------

    hops = select_hops(
        complexity
    )

    # --------------------------------------------------------
    # Step 3: Get neighbours
    # --------------------------------------------------------

    neighbours = get_neighbors(
        graph,
        node_id,
        hops
    )

    # --------------------------------------------------------
    # Step 4: Score neighbours
    # --------------------------------------------------------

    scores = score_neighbors(
        graph,
        neighbours
    )

    # --------------------------------------------------------
    # Step 5: Select top-k
    # --------------------------------------------------------

    ranked = sorted(
        scores.items(),
        key=lambda x: x[1],
        reverse=True
    )

    selected_nodes = [node_id]

    selected_nodes.extend(
        node
        for node, _ in ranked[:top_k]
    )

    # --------------------------------------------------------
    # Step 6: Build subgraph
    # --------------------------------------------------------

    subgraph = graph.subgraph(
        selected_nodes
    ).copy()

    return (
        subgraph,
        complexity,
        hops
    )


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    graph = load_graph()

    print("=" * 60)
    print("ADAPTIVE CONTEXT EXTRACTION")
    print("=" * 60)

    print(
        f"Nodes : {graph.number_of_nodes():,}"
    )

    print(
        f"Edges : {graph.number_of_edges():,}"
    )

    # --------------------------------------------------------
    # Test several transactions
    # --------------------------------------------------------

    sample_nodes = list(
        graph.nodes()
    )[:5]

    for node_id in sample_nodes:

        subgraph, complexity, hops = (
            extract_adaptive_subgraph(
                graph,
                node_id,
                top_k=10
            )
        )

        print("\n" + "-" * 60)

        print(
            f"Transaction : {node_id}"
        )

        print(
            f"Complexity  : {complexity:.4f}"
        )

        print(
            f"Selected hops : {hops}"
        )

        print(
            f"Subgraph nodes : "
            f"{subgraph.number_of_nodes()}"
        )

        print(
            f"Subgraph edges : "
            f"{subgraph.number_of_edges()}"
        )