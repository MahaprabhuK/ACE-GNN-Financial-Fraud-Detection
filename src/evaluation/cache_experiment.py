from pathlib import Path
import pickle
import time

from src.ace.adaptive_context import extract_adaptive_subgraph
from src.cache.graph_cache import GraphCache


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
# WITHOUT CACHE
# ============================================================

def run_without_cache(graph, requests):

    start = time.perf_counter()

    computations = 0
    total_nodes = 0

    for node_id in requests:

        subgraph, complexity, hops = (
            extract_adaptive_subgraph(
                graph,
                node_id,
                top_k=10
            )
        )

        computations += 1
        total_nodes += subgraph.number_of_nodes()

    elapsed = time.perf_counter() - start

    return {
        "time": elapsed,
        "computations": computations,
        "total_nodes": total_nodes,
    }


# ============================================================
# WITH CACHE
# ============================================================

def run_with_cache(graph, requests):

    cache = GraphCache(
        max_size=1000
    )

    start = time.perf_counter()

    computations = 0
    total_nodes = 0

    for node_id in requests:

        key = (
            node_id,
            10
        )

        cached_result = cache.get(key)

        if cached_result is not None:

            subgraph, complexity, hops = (
                cached_result
            )

        else:

            result = extract_adaptive_subgraph(
                graph,
                node_id,
                top_k=10
            )

            cache.put(
                key,
                result
            )

            subgraph, complexity, hops = result

            computations += 1

        total_nodes += subgraph.number_of_nodes()

    elapsed = time.perf_counter() - start

    return {
        "time": elapsed,
        "computations": computations,
        "total_nodes": total_nodes,
        "hits": cache.hits,
        "misses": cache.misses,
        "hit_rate": cache.hit_rate,
    }


# ============================================================
# EXPERIMENT
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("CACHE PERFORMANCE EXPERIMENT")
    print("=" * 60)

    graph = load_graph()

    # --------------------------------------------------------
    # Select transactions
    # --------------------------------------------------------

    sample_nodes = list(graph.nodes())[:100]

    # Simulate repeated requests.
    #
    # Each transaction is requested twice.
    requests = sample_nodes + sample_nodes

    print(
        f"\nUnique transactions : "
        f"{len(sample_nodes)}"
    )

    print(
        f"Total requests      : "
        f"{len(requests)}"
    )

    # --------------------------------------------------------
    # Without cache
    # --------------------------------------------------------

    print("\nRunning WITHOUT cache...")

    no_cache = run_without_cache(
        graph,
        requests
    )

    print(
        f"Time          : "
        f"{no_cache['time']:.4f} seconds"
    )

    print(
        f"ACE computations : "
        f"{no_cache['computations']}"
    )

    print(
        f"Total subgraph nodes : "
        f"{no_cache['total_nodes']}"
    )

    # --------------------------------------------------------
    # With cache
    # --------------------------------------------------------

    print("\nRunning WITH cache...")

    with_cache = run_with_cache(
        graph,
        requests
    )

    print(
        f"Time          : "
        f"{with_cache['time']:.4f} seconds"
    )

    print(
        f"ACE computations : "
        f"{with_cache['computations']}"
    )

    print(
        f"Cache hits    : "
        f"{with_cache['hits']}"
    )

    print(
        f"Cache misses  : "
        f"{with_cache['misses']}"
    )

    print(
        f"Cache hit rate : "
        f"{with_cache['hit_rate']:.2%}"
    )

    print(
        f"Total subgraph nodes : "
        f"{with_cache['total_nodes']}"
    )

    # --------------------------------------------------------
    # Comparison
    # --------------------------------------------------------

    time_saved = (
        no_cache["time"]
        - with_cache["time"]
    )

    if no_cache["time"] > 0:

        reduction = (
            time_saved
            / no_cache["time"]
            * 100
        )

    else:

        reduction = 0.0

    computations_saved = (
        no_cache["computations"]
        - with_cache["computations"]
    )

    print("\n" + "=" * 60)
    print("CACHE COMPARISON")
    print("=" * 60)

    print(
        f"Time saved       : "
        f"{time_saved:.4f} seconds"
    )

    print(
        f"Time reduction   : "
        f"{reduction:.2f}%"
    )

    print(
        f"Computations saved : "
        f"{computations_saved}"
    )