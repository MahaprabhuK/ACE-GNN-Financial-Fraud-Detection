"""
Temporal Graph Context Module for ACE-GNN Financial Fraud Detection

This module enforces causal/temporal masking for graph context extraction.
For any target transaction v at time_step t:
  - No neighbor node u with time_step(u) > t is ever traversed or included.
  - No edge connecting to/from future nodes is included in the subgraph.
  - Edge directions and underlying graph representations are preserved.
"""
from pathlib import Path
import pickle
import networkx as nx


def get_temporal_neighbors(graph, node_id, hops, target_time_step=None):
    """
    Return unique neighbors within the requested number of hops,
    strictly restricted to nodes with time_step <= target_time_step.

    Parameters
    ----------
    graph : nx.DiGraph
        Full transaction graph.
    node_id : int
        Target transaction ID.
    hops : int
        Context depth (1, 2, or 3).
    target_time_step : int, optional
        Maximum allowed observation time_step. If None, defaults to the
        target node's own time_step.

    Returns
    -------
    list
        List of unique valid neighbor node IDs.
    """
    node_data = graph.nodes[node_id]
    if target_time_step is None:
        target_time_step = node_data.get("time_step", 49)

    visited = {node_id}
    frontier = {node_id}

    for _ in range(hops):
        next_frontier = set()

        for node in frontier:
            # Traversal considers successors and predecessors
            # but strictly filters out future nodes (time_step > target_time_step)
            candidates = set(graph.successors(node)) | set(graph.predecessors(node))

            valid_candidates = {
                nbr for nbr in candidates
                if graph.nodes[nbr].get("time_step", 49) <= target_time_step
            }

            next_frontier.update(valid_candidates)

        next_frontier -= visited
        visited.update(next_frontier)
        frontier = next_frontier

    visited.remove(node_id)
    return list(visited)


def extract_causal_subgraph(graph, selected_nodes, target_time_step=None):
    """
    Build an induced subgraph for selected_nodes, explicitly filtering out
    any nodes or edges that violate the causal observation boundary time_step <= target_time_step.
    """
    if target_time_step is not None:
        valid_nodes = [
            node for node in selected_nodes
            if graph.nodes[node].get("time_step", 49) <= target_time_step
        ]
    else:
        valid_nodes = list(selected_nodes)

    subgraph = graph.subgraph(valid_nodes).copy()
    return subgraph


def verify_no_future_leakage(subgraph, target_time_step):
    """
    Validation helper to assert that zero nodes in the subgraph have time_step > target_time_step.
    """
    future_nodes = []
    for node in subgraph.nodes():
        t = subgraph.nodes[node].get("time_step", 49)
        if t > target_time_step:
            future_nodes.append((node, t))
    return len(future_nodes) == 0, future_nodes


if __name__ == "__main__":
    project_root = Path(__file__).resolve().parents[2]
    graph_path = project_root / "data" / "processed" / "transaction_graph.pkl"

    if graph_path.exists():
        with open(graph_path, "rb") as f:
            G = pickle.load(f)

        sample_node = list(G.nodes())[0]
        t_step = G.nodes[sample_node].get("time_step", 1)

        nbrs = get_temporal_neighbors(G, sample_node, hops=2, target_time_step=t_step)
        sub = extract_causal_subgraph(G, [sample_node] + nbrs, target_time_step=t_step)
        valid, leaks = verify_no_future_leakage(sub, t_step)

        print("=" * 60)
        print("TEMPORAL GRAPH CONTEXT VERIFICATION")
        print("=" * 60)
        print(f"Target Node        : {sample_node}")
        print(f"Target time_step   : {t_step}")
        print(f"Temporal 2-Hop Nbrs: {len(nbrs)}")
        print(f"No Future Leakage  : {valid}")
