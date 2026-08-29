import networkx as nx
import pytest

from src.ace.adaptive_context import (
    ACE_WEIGHTS,
    calculate_complexity,
    extract_adaptive_subgraph,
    select_hops,
)


def _graph():

    graph = nx.DiGraph()

    edges = [
        (1, 2), (1, 3), (2, 3), (2, 4),
        (3, 5), (4, 5), (5, 6), (6, 7),
        (7, 8), (8, 9),
    ]

    for node in range(1, 10):

        graph.add_node(
            node,
            time_step=min(node, 49),
            label=node % 2,
            **{
                f"feature_{i}": 0.0
                for i in range(1, 166)
            },
        )

    graph.add_edges_from(edges)

    return graph


def test_weights_sum_to_one():

    assert abs(sum(ACE_WEIGHTS.values()) - 1.0) < 1e-6


def test_complexity_within_bounds():

    graph = _graph()

    for node in graph.nodes():

        score = calculate_complexity(graph, node)

        assert 0.0 <= score <= 1.0


def test_select_hops_thresholds():

    assert select_hops(0.10) == 1

    assert select_hops(0.45) == 2

    assert select_hops(0.90) == 3


def test_subgraph_respects_top_k():

    graph = _graph()

    subgraph, complexity, hops = (
        extract_adaptive_subgraph(
            graph,
            1,
            top_k=3,
        )
    )

    assert subgraph.number_of_nodes() <= 4

    assert hops in (1, 2, 3)

    assert 1 in list(subgraph.nodes())
