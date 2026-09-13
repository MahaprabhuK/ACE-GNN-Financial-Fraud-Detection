"""
Corrected Temporal Adaptive Context Extraction Module (Formulation C)

Implements the scientifically defensible ACE routing formulation:
  Complexity C(v) = 0.70 * (1 - x_degree) + 0.30 * (1 - x_density)
  where:
    x_degree = min(degree(v) / 10.0, 1.0)
    x_density = density of temporal 1-hop neighborhood

  Thresholds T1 and T2 are dynamically computed from training-period P40/P70 percentiles.
"""
from pathlib import Path
import json
import pickle
import networkx as nx

from src.graph.temporal_graph import extract_causal_subgraph, get_temporal_neighbors

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CORRECTED_RESULTS = PROJECT_ROOT / "results" / "temporal_corrected"
CALIBRATION_PATH = CORRECTED_RESULTS / "ace_calibration_corrected.json"
THRESHOLDS_PATH = CORRECTED_RESULTS / "ace_thresholds_corrected.json"

DEFAULT_WEIGHTS = {"degree_deficit": 0.70, "density_deficit": 0.30}
DEFAULT_T1 = 0.8600
DEFAULT_T2 = 0.9300


def load_corrected_calibration(
    calib_path=CALIBRATION_PATH,
    thresh_path=THRESHOLDS_PATH
):
    """
    Load corrected ACE weights and thresholds from artifact JSON files.
    """
    weights = DEFAULT_WEIGHTS
    t1 = DEFAULT_T1
    t2 = DEFAULT_T2

    if Path(calib_path).exists():
        with open(calib_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            weights = data.get("weights", DEFAULT_WEIGHTS)

    if Path(thresh_path).exists():
        with open(thresh_path, "r", encoding="utf-8") as f:
            tdata = json.load(f)
            t1 = tdata.get("threshold_1", DEFAULT_T1)
            t2 = tdata.get("threshold_2", DEFAULT_T2)

    return weights, t1, t2


def calculate_corrected_complexity(graph, node_id, weights=None, max_time_step=None):
    """
    Calculate Directional Structural Complexity C(v) using degree deficit and density deficit.
    Formula C: C(v) = w_deg * (1 - x_degree) + w_dens * (1 - x_density)
    """
    if weights is None:
        weights = DEFAULT_WEIGHTS

    node_data = graph.nodes[node_id]
    t_step = node_data.get("time_step", 49)
    if max_time_step is None:
        max_time_step = t_step

    deg = graph.degree(node_id)
    deg_score = min(deg / 10.0, 1.0)

    nbrs = get_temporal_neighbors(graph, node_id, hops=1, target_time_step=max_time_step)
    if len(nbrs) > 1:
        density = nx.density(graph.subgraph(nbrs).to_undirected())
    else:
        density = 0.0

    w_deg = weights.get("degree_deficit", 0.70)
    w_dens = weights.get("density_deficit", 0.30)

    complexity = w_deg * (1.0 - deg_score) + w_dens * (1.0 - density)
    return complexity


def select_hops_threshold(complexity, t1=DEFAULT_T1, t2=DEFAULT_T2, tol=1e-6):
    """
    Select hop depth (1, 2, or 3) according to specified threshold boundaries T1 and T2
    with numerical tolerance for IEEE 754 floating-point precision truncation.
    """
    if complexity < t1 - tol:
        return 1
    elif complexity < t2 - tol:
        return 2
    else:
        return 3


def extract_corrected_adaptive_subgraph(
    graph,
    node_id,
    weights=None,
    t1=DEFAULT_T1,
    t2=DEFAULT_T2,
    top_k=10
):
    """
    Extract a transaction-specific, temporally valid adaptive subgraph under Formulation C.
    """
    node_data = graph.nodes[node_id]
    target_time_step = node_data.get("time_step", 49)

    complexity = calculate_corrected_complexity(
        graph, node_id, weights=weights, max_time_step=target_time_step
    )
    hops = select_hops_threshold(complexity, t1=t1, t2=t2)

    neighbors = get_temporal_neighbors(
        graph, node_id, hops=hops, target_time_step=target_time_step
    )

    scores = {nbr: graph.degree(nbr) for nbr in neighbors}
    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)

    selected_nodes = [node_id] + [nbr for nbr, _ in ranked[:top_k]]
    subgraph = extract_causal_subgraph(
        graph, selected_nodes, target_time_step=target_time_step
    )

    return subgraph, complexity, hops
