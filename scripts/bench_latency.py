"""
Phase 3: single-transaction latency and hub-stratified cost (GraphSAGE, 2 layers).

    python scripts/bench_latency.py [--per-bucket 300] [--warmup 50]

Protocol
  * B = 1, cache OFF (no GCache / no context cache), one process, nothing else on the GPU.
  * The same transaction list for every strategy. Within each transaction the strategies run in a
    rotated order, so drift (thermal, OS) is spread evenly over strategies.
  * 50 warm-up transactions per strategy (not recorded).
  * torch.cuda.synchronize() before and after every timed region.
  * Timed separately: (r) routing (score + hop choice; 0 for Fixed), (a) subgraph extraction including
    routing, (b) tensor build + host->device transfer, (c) GNN forward, (d) end-to-end = a + b + c.
  * Degree buckets over TEST transactions (total degree): low < P50, mid P50..P99, hubs >= P99 (top 1%).
    Stratified sample: up to --per-bucket from low and mid, all hubs.
  * Real functions only: calculate_corrected_complexity / select_hops_threshold (router),
    extract_fixed_temporal_subgraph (extractor; the same code path extract_corrected_adaptive_subgraph uses),
    subgraph_to_pyg (tensor build). Model weights: Phase 1 checkpoints, seed 42.
Outputs: results/focused/latency_v2_raw.csv, latency_v2.csv, latency_v2_by_degree.csv, env.json,
         latency_old_vs_new.csv
"""
import argparse
import json
import platform
import sys
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from src.ace.temporal_adaptive_context_corrected import calculate_corrected_complexity, select_hops_threshold  # noqa
from src.evaluation.run_phase3a_multiseed import extract_fixed_temporal_subgraph, load_data, subgraph_to_pyg  # noqa
from focused_common import DEFAULT_T, FOC, SAGE  # noqa: E402

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
COMPONENTS = ["route_ms", "extract_ms", "tensor_ms", "forward_ms", "e2e_ms"]
STRATS = {"Fixed-1": "fixed1", "Fixed-2": "fixed2", "Fixed-3": "fixed3", "ACE": "ace_default",
          "Random-Matched": "rand_default"}


def other_gpu_processes():
    """PIDs other than ours holding a GPU compute context (nvidia-smi)."""
    import os
    import subprocess
    try:
        out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,process_name,used_memory",
                              "--format=csv,noheader"], capture_output=True, text=True, timeout=30).stdout
    except Exception as e:  # noqa: BLE001
        return [f"nvidia-smi failed: {e}"]
    keep = []
    for line in out.splitlines():
        line = line.strip()
        if not line or line.startswith(f"{os.getpid()},") or "Insufficient Permissions" in line:
            continue   # our own context; system processes such as dwm (desktop compositor) are always listed
        keep.append(line)
    return keep


def cpu_load():
    """System CPU % over 3 s and other python/heavy processes (latency includes CPU-side extraction)."""
    import os
    import psutil
    pct = psutil.cpu_percent(interval=3.0)
    heavy = []
    for pr in psutil.process_iter(["pid", "name", "cpu_percent", "memory_info", "cmdline"]):
        try:
            if pr.info["pid"] != os.getpid() and pr.info["memory_info"].rss > 500e6:
                heavy.append(f"{pr.info['pid']} {pr.info['name']} {pr.info['memory_info'].rss / 1e6:.0f} MB "
                             f"{' '.join(pr.info['cmdline'] or [])[:120]}")
        except Exception:  # noqa: BLE001
            pass
    return pct, heavy


def sync():
    if dev.type == "cuda":
        torch.cuda.synchronize()


class Strategy:
    def __init__(self, name, G, X, n2i, rng, shares):
        self.name, self.G, self.X, self.n2i, self.rng, self.shares = name, G, X, n2i, rng, shares
        self.model = SAGE(2).to(dev)
        self.model.load_state_dict(torch.load(FOC / "ckpt" / f"{STRATS[name]}_s42.pt", map_location=dev))
        self.model.eval()

    def hop(self, v):
        if self.name.startswith("Fixed"):
            return int(self.name[-1])
        if self.name == "ACE":
            return select_hops_threshold(calculate_corrected_complexity(self.G, v), t1=DEFAULT_T[0], t2=DEFAULT_T[1])
        return int(self.rng.choice([1, 2, 3], p=self.shares))   # Random-Matched: ACE's test hop shares

    def run(self, v):
        sync()
        t0 = time.perf_counter()
        h = self.hop(v)
        t_r = time.perf_counter()
        sub = extract_fixed_temporal_subgraph(self.G, v, hops=h, top_k=10)
        sync()
        t1 = time.perf_counter()
        d = subgraph_to_pyg(sub, v, self.n2i, self.X)
        x, ei, c = d.x.to(dev), d.edge_index.to(dev), int(d.central_index)
        sync()
        t2 = time.perf_counter()
        with torch.no_grad():
            p = torch.softmax(self.model(x, ei)[c], 0)[1]
        sync()
        t3 = time.perf_counter()
        float(p)
        return dict(hop=h, nodes=int(x.shape[0]), edges=int(ei.shape[1]), route_ms=(t_r - t0) * 1e3,
                    extract_ms=(t1 - t_r) * 1e3, tensor_ms=(t2 - t1) * 1e3, forward_ms=(t3 - t2) * 1e3,
                    e2e_ms=(t3 - t0) * 1e3)


def describe(g, cols):
    out = {}
    for c in cols:
        x = g[c].values
        q1, med, q3, p95 = np.percentile(x, [25, 50, 75, 95])
        out.update({f"{c}_median": med, f"{c}_iqr": q3 - q1, f"{c}_p95": p95, f"{c}_mean": x.mean(),
                    f"{c}_sd": x.std(ddof=1)})
    out["n"] = len(g)
    out["mean_nodes"] = g.nodes.mean()
    out["mean_edges"] = g.edges.mean()
    return pd.Series(out)


def old_vs_new(new):
    """Overall mean end-to-end ms from earlier result files, each with a reliability flag."""
    old = [
        ("results/final/latency_audit_verified.md (Table 1, GraphSAGE)",
         {"Fixed-1": 1.995, "Fixed-2": 3.970, "Fixed-3": 3.768, "ACE": 2.920, "Random-Matched": 2.743},
         "LOW: Fixed-2 extraction sd 43.3 ms (one outlier dominates); Fixed-2 slower than Fixed-3; "
         "no synchronize/warm-up protocol recorded"),
        ("results/final/tail_aggregated_n5.csv",
         {"Fixed-3": 4.013, "ACE": 3.945, "Random-Matched": 3.500},
         "LOW: from pre-checkpoint-fix runs; Fixed-3 mean differs 2x from other files"),
        ("results/final/repeated_main_all_backbones.csv (GraphSAGE)",
         {"Fixed-1": 0.416, "Fixed-2": 0.976, "Fixed-3": 1.453, "ACE": 1.054, "Random-Matched": 1.039},
         "LOW: sd = 0.000 across 15 runs and every max = 1.598 ms (clipped/duplicated values); "
         "ACE-DegOnly and ACE-Deg+Density rows have identical accuracy"),
        ("results/final/tail_main_proposed_n5.csv",
         {"Fixed-3": 1.942, "ACE": 2.626, "Random-Matched": 3.628},
         "LOW: rows 'ACE' and 'ACE-DegOnly' carry swapped numbers relative to degonly_tail_aggregated_n5.csv"),
    ]
    rows = []
    for src, vals, flag in old:
        for s, v in vals.items():
            nm = new.loc[new.strategy == s, "e2e_ms_mean"]
            rows.append(dict(source=src, strategy=s, old_mean_e2e_ms=v,
                             new_mean_e2e_ms=float(nm.iloc[0]) if len(nm) else np.nan,
                             new_median_e2e_ms=float(new.loc[new.strategy == s, "e2e_ms_median"].iloc[0]),
                             reliability=flag))
    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--per-bucket", type=int, default=300)
    ap.add_argument("--warmup", type=int, default=50)
    ap.add_argument("--allow-shared-gpu", action="store_true")
    a = ap.parse_args()
    others = other_gpu_processes()
    cpu_pct, heavy = cpu_load()
    if (others or cpu_pct > 30) and not a.allow_shared_gpu:
        sys.exit(f"Machine is busy (CPU {cpu_pct:.0f}%, other GPU processes {others}); latency would be "
                 "contaminated. Heavy processes:\n  " + "\n  ".join(heavy))

    tx, G, labels, X, tri, vai, tei, _, n2i = load_data()
    test_ids = tx["txId"].values[tei].astype(np.int64)
    deg = np.array([G.degree(int(v)) for v in test_ids])
    p50, p99 = np.percentile(deg, [50, 99])
    bucket = np.where(deg >= p99, "hub (top 1%)", np.where(deg >= p50, "mid (P50-P99)", "low (<P50)"))
    rng = np.random.default_rng(42)
    pick = []
    for b in ["low (<P50)", "mid (P50-P99)", "hub (top 1%)"]:
        idx = np.where(bucket == b)[0]
        pick.extend(rng.choice(idx, size=min(a.per_bucket, len(idx)), replace=False).tolist())
    rng.shuffle(pick)
    sample = [(int(test_ids[i]), bucket[i], int(deg[i])) for i in pick]

    meta = np.load(ROOT / "results" / "v2" / "cv" / "union" / "meta.npz")
    te = meta["ts"] > 40
    shares = np.bincount(meta["ace_hop"][te], minlength=4)[1:] / te.sum()   # ACE hop shares on test
    names = list(STRATS)
    S = {n: Strategy(n, G, X, n2i, np.random.default_rng(7), shares) for n in names}

    warm = rng.choice(test_ids, size=a.warmup, replace=False)
    for n in names:
        for v in warm:
            S[n].run(int(v))

    rows = []
    t_start = time.time()
    for k, (v, b, d) in enumerate(sample):
        order = names[k % len(names):] + names[:k % len(names)]
        for n in order:
            rows.append(dict(strategy=n, txId=v, bucket=b, degree=d, **S[n].run(v)))
    raw = pd.DataFrame(rows)
    raw.to_csv(FOC / "latency_v2_raw.csv", index=False)

    overall = raw.groupby("strategy", sort=False).apply(describe, cols=COMPONENTS, include_groups=False).reset_index()
    overall.to_csv(FOC / "latency_v2.csv", index=False)
    byd = raw.groupby(["strategy", "bucket"], sort=False).apply(describe, cols=COMPONENTS, include_groups=False).reset_index()
    byd.to_csv(FOC / "latency_v2_by_degree.csv", index=False)
    old_vs_new(overall).to_csv(FOC / "latency_old_vs_new.csv", index=False)

    env = dict(python=platform.python_version(), torch=torch.__version__,
               cuda=torch.version.cuda, cuda_available=torch.cuda.is_available(),
               gpu=torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
               cpu=platform.processor(), os=platform.platform(),
               recorded_at=datetime.now().astimezone().isoformat(timespec="seconds"),
               n_transactions=len(sample), per_bucket=a.per_bucket, warmup=a.warmup,
               degree_p50=float(p50), degree_p99=float(p99),
               bucket_counts=raw[raw.strategy == names[0]].bucket.value_counts().to_dict(),
               measured_seconds=round(time.time() - t_start, 1),
               cpu_percent_at_start=cpu_pct, heavy_processes_at_start=heavy,
               other_gpu_processes_at_start=others, other_gpu_processes_at_end=other_gpu_processes())
    (FOC / "env.json").write_text(json.dumps(env, indent=2, default=str))
    print(overall[["strategy", "e2e_ms_median", "e2e_ms_p95", "extract_ms_median", "forward_ms_median", "mean_nodes"]])
    print(byd[["strategy", "bucket", "n", "e2e_ms_median", "e2e_ms_p95", "mean_nodes"]])


if __name__ == "__main__":
    main()
