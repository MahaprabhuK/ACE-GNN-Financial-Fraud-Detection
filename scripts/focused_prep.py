"""
Preparation for the focused experiments (results/focused/).

    python scripts/focused_prep.py union     # 2-hop union tensors from the v2 cache (one process, RAM-safe)
    python scripts/focused_prep.py scores    # C(v), degree, density for every labelled node (meta order)
    python scripts/focused_prep.py check     # verify the cached ACE context == per-node pick from h1/h2/h3

The 1-hop and 3-hop unions are reused read-only from results/v2/cv/union (bidir_paper_h1, fixed3).
All are built with extract_fixed_temporal_subgraph(h, top_k=10), the same extractor ACE uses.
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.evaluation.cv_build_union import load_flat, to_union  # noqa: E402

V2_UNION = ROOT / "results" / "v2" / "cv" / "union"
OUT = ROOT / "results" / "focused" / "union"
OUT.mkdir(parents=True, exist_ok=True)


def build_h2():
    meta = np.load(V2_UNION / "meta.npz")
    graphs = load_flat("bidir_paper_h2")
    ys = np.array([int(g.y) for g in graphs])
    assert len(graphs) == len(meta["y"]) and np.array_equal(ys, meta["y"]), "order/label mismatch"
    u = to_union(graphs)
    del graphs
    gc.collect()
    torch.save(u, OUT / "h2.pt")
    print("h2 graphs", len(u["center"]), "mean nodes", round(u["x"].shape[0] / len(u["center"]), 3))


def build_scores():
    import networkx as nx
    from src.evaluation.run_phase3a_multiseed import load_data
    from src.ace.temporal_adaptive_context_corrected import calculate_corrected_complexity, select_hops_threshold
    from src.graph.temporal_graph import get_temporal_neighbors
    meta = np.load(V2_UNION / "meta.npz")
    _, G, _, _, _, _, _, _, _ = load_data()
    ids = meta["ids"]
    C, deg, dens = np.zeros(len(ids)), np.zeros(len(ids), dtype=np.int64), np.zeros(len(ids))
    for i, v in enumerate(ids):
        v = int(v)
        C[i] = calculate_corrected_complexity(G, v)
        deg[i] = G.degree(v)
        nb = get_temporal_neighbors(G, v, hops=1, target_time_step=G.nodes[v].get("time_step", 49))
        dens[i] = nx.density(G.subgraph(nb).to_undirected()) if len(nb) > 1 else 0.0
    hop = np.array([select_hops_threshold(c, t1=0.86, t2=0.93) for c in C])
    assert np.array_equal(hop, meta["ace_hop"]), "recomputed ACE hops differ from cached meta"
    np.savez(OUT / "scores.npz", C=C, deg=deg, dens=dens)
    print("scores ok; distinct C values:", len(np.unique(np.round(C, 9))))


def check():
    meta = np.load(V2_UNION / "meta.npz")
    n = {h: np.diff(torch.load(p, mmap=True)["ptr"].numpy()) for h, p in
         [(1, V2_UNION / "bidir_paper_h1.pt"), (2, OUT / "h2.pt"), (3, V2_UNION / "fixed3.pt")]}
    ace = np.diff(torch.load(V2_UNION / "ace.pt", mmap=True)["ptr"].numpy())
    pick = np.choose(meta["ace_hop"] - 1, [n[1], n[2], n[3]])
    print("ACE context sizes == per-node pick from h1/h2/h3:", np.array_equal(ace, pick),
          "mismatches:", int((ace != pick).sum()))


if __name__ == "__main__":
    {"union": build_h2, "scores": build_scores, "check": check}[sys.argv[1]]()
