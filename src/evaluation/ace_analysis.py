from pathlib import Path
import pickle
import time
from collections import Counter

from src.ace.adaptive_context import extract_adaptive_subgraph


# ============================================================
# PATHS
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

print("=" * 60)
print("ACE ADAPTIVE CONTEXT ANALYSIS")
print("=" * 60)

print("\nLoading transaction graph...")

with open(GRAPH_PATH, "rb") as f:
    graph = pickle.load(f)

print(
    f"Nodes : {graph.number_of_nodes():,}"
)

print(
    f"Edges : {graph.number_of_edges():,}"
)


# ============================================================
# CONFIGURATION
# ============================================================

# Analyse the complete graph.
nodes = list(graph.nodes())

print(
    f"\nTransactions analysed : {len(nodes):,}"
)


# ============================================================
# STATISTICS
# ============================================================

hop_counts = Counter()

complexities = []
subgraph_nodes = []
subgraph_edges = []
extraction_times = []


# ============================================================
# ANALYSIS
# ============================================================

print("\nRunning ACE analysis...")
print("-" * 60)

start_total = time.perf_counter()

for index, node_id in enumerate(nodes, start=1):

    start = time.perf_counter()

    subgraph, complexity, hops = (
        extract_adaptive_subgraph(
            graph,
            node_id,
            top_k=10
        )
    )

    elapsed = time.perf_counter() - start

    # --------------------------------------------------------
    # Record statistics
    # --------------------------------------------------------

    hop_counts[hops] += 1

    complexities.append(complexity)

    subgraph_nodes.append(
        subgraph.number_of_nodes()
    )

    subgraph_edges.append(
        subgraph.number_of_edges()
    )

    extraction_times.append(
        elapsed
    )

    # --------------------------------------------------------
    # Progress
    # --------------------------------------------------------

    if index % 10000 == 0:

        elapsed_total = (
            time.perf_counter()
            - start_total
        )

        print(
            f"Processed {index:,} / "
            f"{len(nodes):,} | "
            f"Time: {elapsed_total:.2f}s"
        )


# ============================================================
# CALCULATE RESULTS
# ============================================================

total = len(nodes)

average_complexity = (
    sum(complexities) / total
)

average_nodes = (
    sum(subgraph_nodes) / total
)

average_edges = (
    sum(subgraph_edges) / total
)

average_extraction_time = (
    sum(extraction_times) / total
)

total_time = (
    time.perf_counter()
    - start_total
)


# ============================================================
# RESULTS
# ============================================================

print("\n")
print("=" * 60)
print("ACE ANALYSIS RESULTS")
print("=" * 60)

print(
    f"\nTotal transactions : {total:,}"
)

print(
    f"Average complexity : "
    f"{average_complexity:.4f}"
)

print(
    f"Average subgraph nodes : "
    f"{average_nodes:.2f}"
)

print(
    f"Average subgraph edges : "
    f"{average_edges:.2f}"
)

print(
    f"Average extraction time : "
    f"{average_extraction_time * 1000:.4f} ms"
)

print(
    f"Total analysis time : "
    f"{total_time:.2f} seconds"
)


# ============================================================
# HOP DISTRIBUTION
# ============================================================

print("\n" + "-" * 60)
print("HOP DISTRIBUTION")
print("-" * 60)

for hop in [1, 2, 3]:

    count = hop_counts[hop]

    percentage = (
        count / total
    ) * 100

    print(
        f"{hop}-hop : "
        f"{count:,} "
        f"({percentage:.2f}%)"
    )


# ============================================================
# COMPLEXITY RANGE
# ============================================================

print("\n" + "-" * 60)
print("COMPLEXITY RANGE")
print("-" * 60)

print(
    f"Minimum : "
    f"{min(complexities):.4f}"
)

print(
    f"Maximum : "
    f"{max(complexities):.4f}"
)


# ============================================================
# SUBGRAPH RANGE
# ============================================================

print("\n" + "-" * 60)
print("SUBGRAPH SIZE RANGE")
print("-" * 60)

print(
    f"Minimum nodes : "
    f"{min(subgraph_nodes)}"
)

print(
    f"Maximum nodes : "
    f"{max(subgraph_nodes)}"
)

print(
    f"Minimum edges : "
    f"{min(subgraph_edges)}"
)

print(
    f"Maximum edges : "
    f"{max(subgraph_edges)}"
)


# ============================================================
# COMPLETION
# ============================================================

print("\n" + "=" * 60)
print("ACE ANALYSIS COMPLETED")
print("=" * 60)