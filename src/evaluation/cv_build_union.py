"""
Convert cached v2 context datasets (lists of PyG Data, order = train+val+test of the
paper split) into compact "union" tensors for fast GPU minibatching in run_v2_ace_cv.py.

    python src/evaluation/cv_build_union.py meta          # node order, time steps, ACE hops
    python src/evaluation/cv_build_union.py <variant>     # one variant per process (RAM-safe)

Variants: in_only_h2, bidir_paper_h1, fixed3, ace, random_matched, ace_causal
(ace_causal = in_only_h1 for ACE-hop-1 hubs, in_only_h2 otherwise).
"""
import gc
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
CACHE = ROOT / "results" / "v2" / "cache"
OUT = ROOT / "results" / "v2" / "cv" / "union"
OUT.mkdir(parents=True, exist_ok=True)


def build_meta():
    from src.evaluation.run_phase3a_multiseed import load_data
    from src.ace.temporal_adaptive_context_corrected import calculate_corrected_complexity, select_hops_threshold
    tx, G, labels, X, tri, vai, tei, cw, n2i = load_data()
    order = np.concatenate([tri, vai, tei])
    ids = tx["txId"].values[order].astype(np.int64)
    ts = tx["time_step"].values[order].astype(np.int64)
    y = labels[order].astype(np.int64)
    ace_hop = np.array([select_hops_threshold(calculate_corrected_complexity(G, int(v)), t1=0.86, t2=0.93)
                        for v in ids], dtype=np.int64)
    indeg = np.array([G.in_degree(int(v)) for v in ids], dtype=np.int64)
    np.savez(OUT / "meta.npz", ids=ids, ts=ts, y=y, ace_hop=ace_hop, indeg=indeg)
    print("meta", len(ids), "ace hop shares", np.bincount(ace_hop)[1:] / len(ids))


def to_union(graphs):
    xs, eis, ptr, eptr, center = [], [], [0], [0], []
    for g in graphs:
        xs.append(g.x)
        eis.append(g.edge_index)
        center.append(ptr[-1] + int(g.central_index))
        ptr.append(ptr[-1] + g.x.shape[0])
        eptr.append(eptr[-1] + g.edge_index.shape[1])
    return dict(x=torch.cat(xs), ei=torch.cat(eis, 1), ptr=torch.tensor(ptr), eptr=torch.tensor(eptr),
                center=torch.tensor(center))


def load_flat(name):
    tr, va, te = torch.load(CACHE / f"{name}.pt", weights_only=False)
    out = list(tr) + list(va) + list(te)
    del tr, va, te
    return out


def build_variant(v):
    meta = np.load(OUT / "meta.npz")
    if v == "ace_causal":
        h1 = load_flat("in_only_h1")
        h2 = load_flat("in_only_h2")
        graphs = [a if hop == 1 else b for a, b, hop in zip(h1, h2, meta["ace_hop"])]
        del h1, h2
    else:
        graphs = load_flat(v)
    ys = np.array([int(g.y) for g in graphs])
    assert len(graphs) == len(meta["y"]) and np.array_equal(ys, meta["y"]), "order/label mismatch"
    u = to_union(graphs)
    del graphs
    gc.collect()
    torch.save(u, OUT / f"{v}.pt")
    print(v, "graphs", len(u["center"]), "nodes", u["x"].shape[0], "edges", u["ei"].shape[1],
          "mean nodes", round(u["x"].shape[0] / len(u["center"]), 3))


if __name__ == "__main__":
    build_meta() if sys.argv[1] == "meta" else build_variant(sys.argv[1])
