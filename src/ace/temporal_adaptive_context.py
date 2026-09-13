"""
Temporal Adaptive Context Extraction Module

This module implements the corrected ACE context extraction pipeline:
  1. Dynamically loads calibrated complexity weights from JSON calibration artifacts.
  2. Applies explicit causal/temporal masking (no future neighbor traversal beyond target time_step).
  3. Uses explicit, reproducible thresholds for 1-hop, 2-hop, and 3-hop routing.
"""
from pathlib import Path
import json
import pickle
import networkx as nx

from src.graph.temporal_graph import extract_causal_subgraph, get_temporal_neighbors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
GRAPH_PATH = PROJECT_ROOT / "data" / "processed" / "transaction_graph.pkl"
TEMPORAL_CALIBRATION_PATH = PROJECT_ROOT / "results" / "metrics" / "ace_calibration_temporal.json"

# Default fallback weights if artifact is missing (matches temporal calibration output)
DEFAULT_WEIGHTS = {"degree": 0.7712, "density": 0.2185, "time": 0.0103}


def load_calibrated_weights(artifact_path=TEMPORAL_CALIBRATION_PATH):
    """
    Load ACE complexity weights explicitly from a calibration JSON artifact.
    """
    if Path(artifact_path).exists():
        with open(artifact_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            weights = data.get("fitted_weights", DEFAULT_WEIGHTS)
            return weights, data
    else:
        return DEFAULT_WEIGHTS, {"status": "default_fallback"}


def calculate_temporal_complexity(graph, node_id, weights=None, max_time_step=None):
    """
    Calculate structural complexity C(v) using explicit weights and temporal neighborhood density.
    """
    if weights is None:
        weights, _ = load_calibrated_weights()

    deg = graph.degree(node_id)
    node_data = graph.nodes[node_id]
    t_step = node_data.get("time_step", 0)

    if max_time_step is None:
        max_time_step = t_step

    # Compute density strictly on temporal 1-hop neighbors
    nbrs = get_temporal_neighbors(graph, node_id, hops=1, target_time_step=max_time_step)
    if len(nbrs) > 1:
        density = nx.density(graph.subgraph(nbrs).to_undirected())
    else:
        density = 0.0

    degree_score = min(deg / 10.0, 1.0)
    density_score = density
    time_score = min(t_step / 49.0, 1.0)

    complexity = (
        weights["degree"] * degree_score
        + weights["density"] * density_score
        + weights["time"] * time_score
    )
    return complexity


def select_hops_threshold(complexity, t1=0.30, t2=0.60):
    """
    Select hop depth (1, 2, or 3) according to specified threshold boundaries T1 and T2.
    """
    if complexity < t1:
        return 1
    elif complexity < t2:
        return 2
    else:
        return 3


def extract_temporal_adaptive_subgraph(
    graph,
    node_id,
    weights=None,
    t1=0.30,
    t2=0.60,
    top_k=10
):
    """
    Extract a transaction-specific, temporally valid adaptive subgraph.

    Steps:
      1. Calculate complexity with explicit weights.
      2. Select hop depth based on thresholds (t1, t2).
      3. Discover neighbors with time_step <= target_time_step.
      4. Score neighbors by degree.
      5. Select top-k.
      6. Build induced causal subgraph.
    """
    node_data = graph.nodes[node_id]
    target_time_step = node_data.get("time_step", 49)

    complexity = calculate_temporal_complexity(graph, node_id, weights=weights, max_time_step=target_time_step)
    hops = select_hops_threshold(complexity, t1=t1, t2=t2)

    neighbors = get_temporal_neighbors(graph, node_id, hops=hops, target_time_step=target_time_step)

    scores = {nbr: graph.degree(nbr) for nbr in neighbors}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    selected_nodes = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    subgraph = extract_causal_subgraph(graph, selected_nodes, target_time_step=target_time_step)

    return subgraph, complexity, hops
