from src.stream.bank_mapping import resolve_account


# ============================================================
# CHAIN TRACER
#
# Given a flagged transaction this module reconstructs the
# surrounding money flow:
#
#   root account -> intermediate hops -> end accounts
#
# Direction follows the transaction graph edges, where an
# edge A -> B represents money flowing from A into B.
# ============================================================

DEFAULT_MAX_DEPTH = 3

DEFAULT_TOP_LEGS = 3


# ============================================================
# NEIGHBOUR HELPERS
# ============================================================

def _successors(graph, node_id):

    return list(graph.successors(node_id))


def _predecessors(graph, node_id):


    return list(graph.predecessors(node_id))


# ============================================================
# DOWNSTREAM EXPANSION
# ============================================================

def collect_downstream(
    graph,
    node_id,
    max_depth=DEFAULT_MAX_DEPTH,
):

    levels = {}

    visited = {node_id}

    frontier = [node_id]

    for depth in range(1, max_depth + 1):

        next_frontier = []

        for node in frontier:

            for neighbour in _successors(
                graph,
                node,
            ):

                if neighbour in visited:

                    continue

                visited.add(neighbour)

                next_frontier.append(neighbour)

        if not next_frontier:

            break

        levels[depth] = next_frontier

        frontier = next_frontier

    return visited, levels


def collect_upstream(
    graph,
    node_id,
    max_depth=DEFAULT_MAX_DEPTH,
):

    visited = {node_id}

    frontier = [node_id]

    upstream_edges = []

    for depth in range(1, max_depth + 1):

        next_frontier = []

        for node in frontier:

            for neighbour in _predecessors(
                graph,
                node,
            ):

                if neighbour in visited:

                    continue

                visited.add(neighbour)

                next_frontier.append(neighbour)

                upstream_edges.append(
                    (neighbour, node)
                )

        if not next_frontier:

            break

        frontier = next_frontier

    return visited, upstream_edges


# ============================================================
# BEAM-SEARCH PATH FOLLOWING
#
# Walks downstream keeping the `beam_width` most suspicious
# partial routes at every depth (instead of committing to a
# single greedy successor). Returns the highest-scoring
# complete route found.
# ============================================================

DEFAULT_BEAM_WIDTH = 2


def _path_score(path, fraud_scores):

    added = path[1:]

    if not added:

        return 0.0

    return (
        sum(
            fraud_scores.get(node, 0.0)
            for node in added
        )
        / len(added)
    )


def follow_leg(
    graph,
    start_node,
    fraud_scores,
    max_depth=DEFAULT_MAX_DEPTH,
    beam_width=DEFAULT_BEAM_WIDTH,
):

    beams = [[start_node]]

    best_path = [start_node]

    best_key = (0.0, 0)

    for _ in range(max_depth):

        expansions = []

        for path in beams:

            current = path[-1]

            successors = [
                node
                for node in _successors(graph, current)
                if node not in path
            ]

            for successor in successors:

                expansions.append(
                    path + [successor]
                )

        if not expansions:

            break

        expansions.sort(

            key=lambda path: _path_score(
                path,
                fraud_scores,
            ),

            reverse=True,

        )

        beams = expansions[:beam_width]

        leader = beams[0]

        candidate_key = (
            _path_score(leader, fraud_scores),
            len(leader),
        )

        if candidate_key > best_key:

            best_key = candidate_key

            best_path = list(leader)

    return best_path


# ============================================================
# FULL INVESTIGATION CHAIN
# ============================================================

def investigate_transaction(
    graph,
    model,
    predict_fn,
    tx_id,
    max_depth=DEFAULT_MAX_DEPTH,
    top_legs=DEFAULT_TOP_LEGS,
    risk_threshold=0.5,
    beam_width=DEFAULT_BEAM_WIDTH,
):

    # --------------------------------------------------------
    # 1. Upstream context (root discovery)
    # --------------------------------------------------------

    upstream_nodes, upstream_edges = collect_upstream(
        graph,
        tx_id,
        max_depth=max_depth,
    )

    # --------------------------------------------------------
    # 2. Downstream expansion
    # --------------------------------------------------------

    downstream_nodes, levels = collect_downstream(
        graph,
        tx_id,
        max_depth=max_depth,
    )

    # --------------------------------------------------------
    # 3. Fraud scoring of every involved transaction
    #
    # The central transaction is scored by the caller's own
    # prediction; neighbours are scored individually.
    # --------------------------------------------------------

    fraud_scores = {}

    central_result = predict_fn(tx_id)

    fraud_scores[tx_id] = central_result[
        "fraud_probability"
    ]

    for node in (upstream_nodes | downstream_nodes) - {tx_id}:

        try:

            result = predict_fn(node)

            fraud_scores[node] = result[
                "fraud_probability"
            ]

        except Exception:

            fraud_scores[node] = 0.0

    # --------------------------------------------------------
    # 4. Root selection
    #
    # The root is the highest-scoring reachable predecessor.
    # If no upstream exists the flagged transaction itself
    # is treated as the origin.
    # --------------------------------------------------------

    upstream_only = upstream_nodes - {tx_id}

    if upstream_only:

        root_id = max(
            upstream_only,
            key=lambda node: fraud_scores.get(node, 0.0),
        )

    else:

        root_id = tx_id

    # --------------------------------------------------------
    # 5. Money-flow legs
    #
    # Each leg beam-searches the most suspicious route away
    # from the flagged transaction towards an end account.
    # --------------------------------------------------------

    direct_successors = _successors(graph, tx_id)

    legs = []

    for successor in direct_successors:

        leg_path = follow_leg(
            graph,
            successor,
            fraud_scores,
            max_depth=max_depth,
            beam_width=beam_width,
        )

        legs.insert(0, [tx_id] + leg_path)

    legs.sort(

        key=lambda path: sum(
            fraud_scores.get(node, 0.0)
            for node in path
        ),

        reverse=True,

    )

    legs = legs[:top_legs]

    # --------------------------------------------------------
    # 6. Resolve every node to a banking identity
    # --------------------------------------------------------

    def build_record(node_id, role):

        time_step = graph.nodes[node_id].get(
            "time_step",
            1,
        )

        record = resolve_account(
            node_id,
            time_step=time_step,
            role=role,
        )

        record["fraud_probability"] = round(
            fraud_scores.get(node_id, 0.0),
            4,
        )

        record["is_flagged"] = (
            node_id == tx_id
        )

        return record

    chain = {
        "flagged_tx": tx_id,
        "risk_threshold": risk_threshold,
        "root": build_record(root_id, "root"),
        "flagged": build_record(tx_id, "flagged"),
        "legs": [],
    }

    for leg_index, leg_path in enumerate(legs, 1):

        records = [
            build_record(node_id, "leg")
            for node_id in leg_path
        ]

        chain["legs"].append({
            "leg_number": leg_index,
            "hops": len(leg_path) - 1,
            "nodes": records,
        })

    # --------------------------------------------------------
    # 7. Summary statistics
    # --------------------------------------------------------

    all_scores = list(fraud_scores.values())

    chain["summary"] = {
        "transactions_examined": len(all_scores),
        "suspicious_count": sum(
            1
            for score in all_scores
            if score >= risk_threshold
        ),
        "max_fraud_probability": max(all_scores),
        "avg_fraud_probability": (
            sum(all_scores) / len(all_scores)
        ),
        "total_amount_inr": round(
            sum(
                record["amount_inr"]
                for leg in chain["legs"]
                for record in leg["nodes"]
            ),
            2,
        ),
    }

    return chain


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    import pickle
    from pathlib import Path

    PROJECT_ROOT = Path(__file__).resolve().parents[2]

    GRAPH_PATH = (
        PROJECT_ROOT
        / "data"
        / "processed"
        / "transaction_graph.pkl"
    )

    print("=" * 60)
    print("CHAIN TRACER TEST")
    print("=" * 60)

    with open(GRAPH_PATH, "rb") as f:
        graph = pickle.load(f)

    # --------------------------------------------------------
    # Find a transaction that actually has downstream flow
    # --------------------------------------------------------

    tx_id = None

    for node in graph.nodes():

        if (
            graph.out_degree(node) >= 2
            and graph.in_degree(node) >= 1
        ):

            tx_id = node

            break

    print(f"Test transaction : {tx_id}")

    # --------------------------------------------------------
    # Dummy scorer so the test runs without the model
    # --------------------------------------------------------

    import random

    rng = random.Random(42)

    def fake_predict(node):

        return {
            "fraud_probability": rng.random(),
        }

    chain = investigate_transaction(
        graph,
        None,
        fake_predict,
        tx_id,
        max_depth=2,
        top_legs=2,
    )

    print(f"\nRoot     : {chain['root']['holder']} "
          f"@ {chain['root']['bank']} {chain['root']['ifsc']}")

    print(f"Flagged  : {chain['flagged']['holder']} "
          f"@ {chain['flagged']['branch']}, {chain['flagged']['city']}")

    for leg in chain["legs"]:

        print(f"\nLeg {leg['leg_number']} ({leg['hops']} hops):")

        for record in leg["nodes"]:

            print(
                f"   {record['account_id']} | "
                f"{record['holder']:<18} | "
                f"{record['city']:<14} | "
                f"p={record['fraud_probability']:.3f}"
            )

    print("\nSummary:")

    for key, value in chain["summary"].items():

        print(f"   {key}: {value}")

    print("\n" + "=" * 60)
    print("CHAIN TRACER TEST COMPLETED")
    print("=" * 60)
