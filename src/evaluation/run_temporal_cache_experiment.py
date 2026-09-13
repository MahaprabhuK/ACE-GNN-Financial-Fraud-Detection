"""
Phase 9: Standalone Cache Performance Experiment

Evaluates the in-memory LRU GraphCache as an independent system optimization.
Workload: Sequential Stream Replay with repeated transaction requests (1,500 total queries over 500 unique test transactions).

Measures:
  - Cache Disabled vs Cache Enabled
  - Hit Rate (%) & Miss Rate (%)
  - Context Extraction Latency (ms/req)
  - End-to-End Latency (ms/req)
  - Total Latency Reduction (%)
"""
from pathlib import Path
import json
import pickle
import time
import numpy as np
import pandas as pd
import torch

from src.models.gnn_model import GCNModel
from src.cache.graph_cache import GraphCache
from src.evaluation.temporal_split import create_temporal_splits, SEED
from src.ace.temporal_adaptive_context import (
    extract_temporal_adaptive_subgraph,
    load_calibrated_weights,
)
from src.models.ace_gnn import subgraph_to_pyg

PROJECT_ROOT = Path(__file__).resolve().parents[2]
PROCESSED_DATA = PROJECT_ROOT / "data" / "processed"
MODEL_DIR = PROJECT_ROOT / "results" / "models" / "temporal"
RESULTS_METRICS = PROJECT_ROOT / "results" / "metrics"
RESULTS_METRICS.mkdir(parents=True, exist_ok=True)

TOP_K = 10
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def run_cache_experiment():
    print("=" * 70)
    print("PHASE 9 — STANDALONE CACHE PERFORMANCE BENCHMARK")
    print("=" * 70)

    transactions = pd.read_csv(PROCESSED_DATA / "processed_transactions.csv")
    with open(PROCESSED_DATA / "transaction_graph.pkl", "rb") as f:
        graph = pickle.load(f)

    weights, _ = load_calibrated_weights()
    thresh_path = RESULTS_METRICS / "ace_thresholds_temporal.json"
    if thresh_path.exists():
        with open(thresh_path, "r", encoding="utf-8") as f:
            thresh_data = json.load(f)
            t1 = thresh_data["threshold_1"]
            t2 = thresh_data["threshold_2"]
    else:
        t1, t2 = 0.0800, 0.1500

    # Load ACE GCN model
    ace_model = GCNModel(input_dim=165, hidden_dim=64, output_dim=2).to(device)
    ace_model.load_state_dict(torch.load(MODEL_DIR / "temporal_ace_gcn.pt", map_location=device))
    ace_model.eval()

    _, _, test_idx = create_temporal_splits(transactions)
    test_nodes = transactions.iloc[test_idx[:500]]["txId"].astype(int).tolist()

    # Defined Workload: 1,500 total requests (each node requested 3 times across a stream)
    workload_requests = test_nodes * 3
    total_reqs = len(workload_requests)

    print(f"Workload Specification:")
    print(f"  Unique Test Transactions : {len(test_nodes):,}")
    print(f"  Total Replayed Queries  : {total_reqs:,}")
    print(f"  Device                   : {device}")

    # ------------------------------------------------------------
    # 1. RUN WITHOUT CACHE
    # ------------------------------------------------------------
    print("\nExecuting Workload WITHOUT Cache...")
    ctx_times_no = []
    e2e_times_no = []

    for tx_id in workload_requests:
        t_ctx0 = time.perf_counter()
        subgraph, comp, hops = extract_temporal_adaptive_subgraph(
            graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K
        )
        t_ctx = (time.perf_counter() - t_ctx0) * 1000.0

        t_gcn0 = time.perf_counter()
        pyg_data, _ = subgraph_to_pyg(subgraph)
        central_idx = list(subgraph.nodes()).index(tx_id)
        pyg_data = pyg_data.to(device)

        with torch.no_grad():
            out = ace_model(pyg_data.x, pyg_data.edge_index)
            prob = torch.softmax(out, dim=1)[central_idx, 1].item()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gcn = (time.perf_counter() - t_gcn0) * 1000.0

        ctx_times_no.append(t_ctx)
        e2e_times_no.append(t_ctx + t_gcn)

    # ------------------------------------------------------------
    # 2. RUN WITH CACHE
    # ------------------------------------------------------------
    print("Executing Workload WITH Cache...")
    cache = GraphCache(max_size=1000)

    ctx_times_with = []
    e2e_times_with = []

    for tx_id in workload_requests:
        cache_key = (tx_id, TOP_K)
        cached_result = cache.get(cache_key)

        if cached_result is not None:
            # Cache Hit: zero extraction cost
            t_ctx = 0.0
            subgraph, comp, hops = cached_result
        else:
            # Cache Miss: run extraction and store
            t_ctx0 = time.perf_counter()
            subgraph, comp, hops = extract_temporal_adaptive_subgraph(
                graph, tx_id, weights=weights, t1=t1, t2=t2, top_k=TOP_K
            )
            t_ctx = (time.perf_counter() - t_ctx0) * 1000.0
            cache.put(cache_key, (subgraph, comp, hops))

        t_gcn0 = time.perf_counter()
        pyg_data, _ = subgraph_to_pyg(subgraph)
        central_idx = list(subgraph.nodes()).index(tx_id)
        pyg_data = pyg_data.to(device)

        with torch.no_grad():
            out = ace_model(pyg_data.x, pyg_data.edge_index)
            prob = torch.softmax(out, dim=1)[central_idx, 1].item()

        if device.type == "cuda":
            torch.cuda.synchronize()
        t_gcn = (time.perf_counter() - t_gcn0) * 1000.0

        ctx_times_with.append(t_ctx)
        e2e_times_with.append(t_ctx + t_gcn)

    # ------------------------------------------------------------
    # SUMMARY REPORT
    # ------------------------------------------------------------
    mean_ctx_no = float(np.mean(ctx_times_no))
    mean_e2e_no = float(np.mean(e2e_times_no))

    mean_ctx_with = float(np.mean(ctx_times_with))
    mean_e2e_with = float(np.mean(e2e_times_with))

    time_saved_pct = float(((mean_e2e_no - mean_e2e_with) / mean_e2e_no) * 100.0)

    summary_data = {
        "workload": "Sequential Stream Replay (3 requests per node)",
        "total_requests": total_reqs,
        "unique_nodes": len(test_nodes),
        "cache_stats": {
            "capacity": cache.max_size,
            "hits": cache.hits,
            "misses": cache.misses,
            "hit_rate_pct": round(cache.hit_rate * 100.0, 2),
            "miss_rate_pct": round((1.0 - cache.hit_rate) * 100.0, 2),
        },
        "without_cache": {
            "mean_context_extraction_time_ms": round(mean_ctx_no, 4),
            "mean_end_to_end_latency_ms": round(mean_e2e_no, 4),
        },
        "with_cache": {
            "mean_context_extraction_time_ms": round(mean_ctx_with, 4),
            "mean_end_to_end_latency_ms": round(mean_e2e_with, 4),
        },
        "latency_reduction_pct": round(time_saved_pct, 2),
    }

    out_file = RESULTS_METRICS / "temporal_cache_benchmark.json"
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(summary_data, f, indent=2)

    print("\n" + "=" * 64)
    print("CACHE BENCHMARK RESULTS")
    print("=" * 64)
    print(f"Hit Rate                     : {summary_data['cache_stats']['hit_rate_pct']}% ({cache.hits} hits, {cache.misses} misses)")
    print(f"Context Extraction (No Cache): {mean_ctx_no:.4f} ms/req")
    print(f"Context Extraction (Cache)   : {mean_ctx_with:.4f} ms/req")
    print(f"End-to-End Latency (No Cache): {mean_e2e_no:.4f} ms/req")
    print(f"End-to-End Latency (Cache)   : {mean_e2e_with:.4f} ms/req")
    print(f"End-to-End Latency Reduction : {time_saved_pct:.2f}%")
    print(f"\nSaved cache benchmark to: {out_file}")


if __name__ == "__main__":
    run_cache_experiment()
