import networkx as nx
import pytest

from src.investigation.chain_tracer import (
    follow_leg,
    investigate_transaction,
)


def _graph():

    graph = nx.DiGraph()

    edges = [
        (1, 2), (2, 3), (3, 4),
        (2, 5), (5, 6),
        (1, 7),
    ]

    for node in range(1, 8):

        graph.add_node(
            node,
            time_step=1,
            label=0,
        )

    graph.add_edges_from(edges)

    return graph


def scores():

    return {
        1: 0.9,
        2: 0.1,
        3: 0.2,
        4: 0.2,
        5: 0.8,
        6: 0.85,
        7: 0.05,
    }


def test_beam_finds_suspicious_route():

    graph = _graph()

    path = follow_leg(
        graph,
        1,
        scores(),
        max_depth=3,
        beam_width=2,
    )

    assert path[0] == 1

    assert path[-1] == 6


def test_beam_width_one_is_greedy():

    graph = _graph()

    path = follow_leg(
        graph,
        1,
        scores(),
        max_depth=3,
        beam_width=1,
    )

    assert path == [1, 2, 5, 6]


def test_investigation_structure():

    graph = _graph()

    def predict_fn(node):

        probability = scores().get(node, 0.0)

        return {"fraud_probability": probability}

    chain = investigate_transaction(
        graph,
        None,
        predict_fn,
        tx_id=2,
        max_depth=2,
        top_legs=2,
        beam_width=2,
    )

    for key in ("flagged_tx", "root", "flagged", "legs", "summary"):

        assert key in chain

    assert chain["flagged"]["is_flagged"] is True

    assert len(chain["legs"]) <= 2

    for leg in chain["legs"]:

        assert leg["nodes"][0]["fraud_probability"] >= 0.0

        assert leg["hops"] == len(leg["nodes"]) - 1
