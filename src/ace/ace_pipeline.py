from pathlib import Path
import pickle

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
# ACE + CACHE PIPELINE
# ============================================================

def get_adaptive_context(
    graph,
    cache,
    node_id,
    top_k=10
):
    """
    Retrieve an adaptive context for a transaction.

    Cache HIT:
        Return previously computed context.

    Cache MISS:
        Run ACE adaptive context extraction,
        store the result, and return it.
    """

    # --------------------------------------------------------
    # Cache key
    # --------------------------------------------------------

    key = (
        node_id,
        top_k
    )

    # --------------------------------------------------------
    # Cache lookup
    # --------------------------------------------------------

    cached_result = cache.get(key)

    if cached_result is not None:

        return cached_result, True

    # --------------------------------------------------------
    # Cache MISS → run ACE
    # --------------------------------------------------------

    result = extract_adaptive_subgraph(
        graph,
        node_id,
        top_k=top_k
    )

    # --------------------------------------------------------
    # Store result
    # --------------------------------------------------------

    cache.put(
        key,
        result
    )

    return result, False


# ============================================================
# TEST
# ============================================================

if __name__ == "__main__":

    print("=" * 60)
    print("ACE + GRAPH CACHE TEST")
    print("=" * 60)

    graph = load_graph()

    cache = GraphCache(
        max_size=100
    )

    sample_node = list(
        graph.nodes()
    )[0]

    # --------------------------------------------------------
    # First request
    # --------------------------------------------------------

    result, cache_hit = get_adaptive_context(
        graph,
        cache,
        sample_node,
        top_k=10
    )

    subgraph, complexity, hops = result

    print("\nFirst request")

    print(
        f"Transaction : {sample_node}"
    )

    print(
        f"Complexity  : {complexity:.4f}"
    )

    print(
        f"Hops        : {hops}"
    )

    print(
        f"Subgraph nodes : "
        f"{subgraph.number_of_nodes()}"
    )

    print(
        f"Cache hit   : {cache_hit}"
    )

    # --------------------------------------------------------
    # Second request
    # --------------------------------------------------------

    result, cache_hit = get_adaptive_context(
        graph,
        cache,
        sample_node,
        top_k=10
    )

    subgraph, complexity, hops = result

    print("\nSecond request")

    print(
        f"Transaction : {sample_node}"
    )

    print(
        f"Complexity  : {complexity:.4f}"
    )

    print(
        f"Hops        : {hops}"
    )

    print(
        f"Subgraph nodes : "
        f"{subgraph.number_of_nodes()}"
    )

    print(
        f"Cache hit   : {cache_hit}"
    )

    # --------------------------------------------------------
    # Statistics
    # --------------------------------------------------------

    print("\nCache statistics")

    stats = cache.stats()

    print(
        f"Cache size : {stats['size']}"
    )

    print(
        f"Hits       : {stats['hits']}"
    )

    print(
        f"Misses     : {stats['misses']}"
    )

    print(
        f"Hit rate   : "
        f"{stats['hit_rate']:.2%}"
    )