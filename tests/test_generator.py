import networkx as nx
import pytest

from src.stream.generator import TransactionStream


def _graph():

    graph = nx.DiGraph()

    # time steps 1 and 2 only, deterministic labels

    nodes = {
        1: 1, 2: 1, 3: 2,   # illicit
        4: 1, 5: 2, 6: 2,   # unknown
    }

    for node, step in nodes.items():

        graph.add_node(
            node,
            label=1 if node <= 3 else -1,
            time_step=step,
        )

    graph.add_edges_from([(1, 4), (2, 5), (3, 6)])

    return graph


def test_random_mode_returns_events():

    stream = TransactionStream(_graph(), seed=1)

    events = stream.generate_batch(5)

    assert len(events) == 5

    for event in events:

        assert "holder" in event

        assert "received_at" in event


def test_replay_follows_time_order():

    stream = TransactionStream(
        _graph(),
        seed=1,
        replay=True,
    )

    seen_steps = []

    for _ in range(6):

        event = stream.generate_event()

        seen_steps.append(event["time_step"])

    non_decreasing = all(
        seen_steps[i] <= seen_steps[i + 1]
        for i in range(len(seen_steps) - 1)
    )

    wrapped = (
        seen_steps[0] == 2
        and 1 in seen_steps[3:]
    )

    assert non_decreasing or wrapped


def test_replay_batch_stays_in_one_step():

    stream = TransactionStream(
        _graph(),
        seed=1,
        replay=True,
    )

    events = stream.generate_batch(2)

    steps = {event["time_step"] for event in events}

    assert len(steps) == 1


def test_fraud_bias_extremes():

    graph = _graph()

    licit_stream = TransactionStream(
        graph,
        seed=3,
        fraud_bias=0.0,
    )

    event = licit_stream.generate_event()

    assert graph.nodes[event["tx_id"]]["label"] != 1
