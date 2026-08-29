from pathlib import Path
import json
import pickle
import random
import sys
import time

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import torch

from src.ace.ace_pipeline import get_adaptive_context
from src.ace.adaptive_context import extract_adaptive_subgraph
from src.cache.graph_cache import GraphCache
from src.stream.generator import TransactionStream

# ============================================================
# CONFIGURATION
# ============================================================

SEED = 42
PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
ABLATION_DIR = PROJECT_ROOT / "results" / "ace_ablation"
ABLATION_DIR.mkdir(parents=True, exist_ok=True)

random.seed(SEED)
np.random.seed(SEED)

print("=" * 64)
print("CACHE PERFORMANCE EXPERIMENT (Step 13)")
print("Comparing ACE + Cache vs ACE without Cache across Workloads")
print("=" * 64)

# Load Graph
with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
    graph = pickle.load(f)

# ============================================================
# WORKLOAD PATTERN A: REPEATED REQUESTS
# (Each transaction in a 500-sample block requested 3 times)
# ============================================================

sample_nodes = list(graph.nodes())[:500]
pattern_a_requests = sample_nodes * 3  # 1500 total requests

print(f"\n[Pattern A] Repeated Requests: {len(sample_nodes)} unique nodes, {len(pattern_a_requests)} total queries")

# Pattern A Without Cache
t0 = time.perf_counter()
nodes_no_cache_a = 0
for tx_id in pattern_a_requests:
    subgraph, _, _ = extract_adaptive_subgraph(graph, tx_id, top_k=10)
    nodes_no_cache_a += subgraph.number_of_nodes()
time_no_cache_a = time.perf_counter() - t0

# Pattern A With Cache
cache_a = GraphCache(max_size=1000)
t0 = time.perf_counter()
nodes_cache_a = 0
for tx_id in pattern_a_requests:
    result, hit = get_adaptive_context(graph, cache_a, tx_id, top_k=10)
    subgraph, _, _ = result
    nodes_cache_a += subgraph.number_of_nodes()
time_cache_a = time.perf_counter() - t0

pattern_a_stats = {
    "pattern": "Pattern A (Repeated Requests)",
    "total_requests": len(pattern_a_requests),
    "unique_transactions": len(sample_nodes),
    "no_cache_time_s": float(time_no_cache_a),
    "cache_time_s": float(time_cache_a),
    "time_saved_s": float(time_no_cache_a - time_cache_a),
    "latency_reduction_pct": float(((time_no_cache_a - time_cache_a) / time_no_cache_a) * 100),
    "no_cache_avg_latency_ms": float((time_no_cache_a / len(pattern_a_requests)) * 1000),
    "cache_avg_latency_ms": float((time_cache_a / len(pattern_a_requests)) * 1000),
    "hits": cache_a.hits,
    "misses": cache_a.misses,
    "hit_rate_pct": float(cache_a.hit_rate * 100),
    "extractions_without_cache": len(pattern_a_requests),
    "extractions_with_cache": cache_a.misses,
}

print(f"  Without Cache : {time_no_cache_a:.4f}s ({pattern_a_stats['no_cache_avg_latency_ms']:.3f} ms/req)")
print(f"  With Cache    : {time_cache_a:.4f}s ({pattern_a_stats['cache_avg_latency_ms']:.3f} ms/req)")
print(f"  Hit Rate      : {pattern_a_stats['hit_rate_pct']:.2f}% ({cache_a.hits} hits, {cache_a.misses} misses)")
print(f"  Latency Saved : {pattern_a_stats['latency_reduction_pct']:.2f}%")


# ============================================================
# WORKLOAD PATTERN B: REALISTIC SEQUENTIAL STREAM REPLAY
# (Replaying time steps 1-5, total 1500 stream events)
# ============================================================

stream = TransactionStream(graph, seed=SEED, replay=True)
stream_events = [stream.generate_event() for _ in range(1500)]
pattern_b_tx_ids = [event["tx_id"] for event in stream_events]
unique_stream_tx = len(set(pattern_b_tx_ids))

print(f"\n[Pattern B] Sequential Stream Replay: {len(pattern_b_tx_ids)} events ({unique_stream_tx} unique tx_ids)")

# Pattern B Without Cache
t0 = time.perf_counter()
for tx_id in pattern_b_tx_ids:
    extract_adaptive_subgraph(graph, tx_id, top_k=10)
time_no_cache_b = time.perf_counter() - t0

# Pattern B With Cache
cache_b = GraphCache(max_size=1000)
t0 = time.perf_counter()
for tx_id in pattern_b_tx_ids:
    get_adaptive_context(graph, cache_b, tx_id, top_k=10)
time_cache_b = time.perf_counter() - t0

pattern_b_stats = {
    "pattern": "Pattern B (Realistic Sequential Stream)",
    "total_requests": len(pattern_b_tx_ids),
    "unique_transactions": unique_stream_tx,
    "no_cache_time_s": float(time_no_cache_b),
    "cache_time_s": float(time_cache_b),
    "time_saved_s": float(time_no_cache_b - time_cache_b),
    "latency_reduction_pct": float(((time_no_cache_b - time_cache_b) / time_no_cache_b) * 100) if time_no_cache_b > 0 else 0.0,
    "no_cache_avg_latency_ms": float((time_no_cache_b / len(pattern_b_tx_ids)) * 1000),
    "cache_avg_latency_ms": float((time_cache_b / len(pattern_b_tx_ids)) * 1000),
    "hits": cache_b.hits,
    "misses": cache_b.misses,
    "hit_rate_pct": float(cache_b.hit_rate * 100),
    "extractions_without_cache": len(pattern_b_tx_ids),
    "extractions_with_cache": cache_b.misses,
}

print(f"  Without Cache : {time_no_cache_b:.4f}s ({pattern_b_stats['no_cache_avg_latency_ms']:.3f} ms/req)")
print(f"  With Cache    : {time_cache_b:.4f}s ({pattern_b_stats['cache_avg_latency_ms']:.3f} ms/req)")
print(f"  Hit Rate      : {pattern_b_stats['hit_rate_pct']:.2f}% ({cache_b.hits} hits, {cache_b.misses} misses)")
print(f"  Latency Saved : {pattern_b_stats['latency_reduction_pct']:.2f}%")

# Save cache summary
cache_summary = {
    "pattern_a_repeated": pattern_a_stats,
    "pattern_b_stream": pattern_b_stats,
}

with open(ABLATION_DIR / "cache_benchmark.json", "w", encoding="utf-8") as f:
    json.dump(cache_summary, f, indent=2)

print(f"\nSaved: {ABLATION_DIR / 'cache_benchmark.json'}")
