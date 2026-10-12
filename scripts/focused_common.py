"""
Shared code for the focused experiments (budget sweep, depth-matched layers).

Training protocol is identical to src/evaluation/run_v2_ace_cv.py (fold 0 = paper split, train t<=34,
val 35-40, test 41-49): GraphSAGE, Adam lr 0.01, wd 5e-4, batch 256, 100 epochs, class weights
n/(2 n_c), checkpoint = best validation ROC-AUC (deep copy), deterministic CUDA. Only the number of
SAGE layers is a parameter (default 2, as in all earlier runs).

Every routed context is a per-node pick from three precomputed unions (1/2/3-hop, global-degree top-10
cap, same extractor as ACE); scripts/focused_prep.py check verifies this reproduces the cached ACE contexts.
"""
import os
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import copy
import json
import random
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score
from torch_geometric.nn import SAGEConv

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
FOC = ROOT / "results" / "focused"
V2_UNION = ROOT / "results" / "v2" / "cv" / "union"
UNION_PATHS = {1: V2_UNION / "bidir_paper_h1.pt", 2: FOC / "union" / "h2.pt", 3: V2_UNION / "fixed3.pt"}

SEEDS = [42, 123, 456, 789, 2024, 3000, 4000, 5000, 6000, 7000]
BUDGETS = [5.25, 6.12, 6.81, "default", 8.44, 9.13]  # target mean context nodes on TRAIN (points ACE can reach; see AUDIT.md); "default" = T1 0.86, T2 0.93
DEFAULT_T = (0.86, 0.93)
TOL = 1e-6                                          # same tolerance as select_hops_threshold

dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.use_deterministic_algorithms(True)


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)
    torch.cuda.manual_seed_all(s)


def load_meta():
    m = np.load(V2_UNION / "meta.npz")
    s = np.load(FOC / "union" / "scores.npz")
    ts = m["ts"]
    split = np.where(ts <= 34, 0, np.where(ts <= 40, 1, 2))   # 0 train, 1 val, 2 test
    return dict(y=m["y"], ts=ts, ids=m["ids"], split=split, C=s["C"], deg=s["deg"], dens=s["dens"])


def context_sizes():
    """Per-node (nodes, edges) for hop 1/2/3 contexts, meta order."""
    out = {}
    for h, p in UNION_PATHS.items():
        u = torch.load(p, mmap=True)
        out[h] = (np.diff(u["ptr"].numpy()), np.diff(u["eptr"].numpy()))
    return out


# ---------------------------------------------------------------- routing
def route(score, t1, t2):
    """Higher score -> deeper context. Same rule as select_hops_threshold."""
    return np.where(score < t1 - TOL, 1, np.where(score < t2 - TOL, 2, 3))


def path_thresholds(score_train, s):
    """1-D family through default ACE proportions: p1 = 0.4 s, p2 = 0.7 s (clipped). s=0 -> all 3-hop."""
    p1, p2 = min(0.4 * s, 1.0), min(0.7 * s, 1.0)
    q = lambda p: np.inf if p >= 1.0 else np.quantile(score_train, p)  # noqa: E731
    return q(p1), q(p2)


DEFAULT_SHARES = np.array([0.40, 0.30, 0.30])  # ACE's design intent: P40 / P70 split of the score


def calibrate(score, split, nodes, budget):
    """Pick (T1, T2) on the TRAINING split so mean train context nodes is closest to budget.

    C(v) is heavily tied (degree 1/2/3 with zero density = 86% of training nodes), so a 1-D quantile path
    reaches only a few costs. We search every pair of cut points between distinct score values; among pairs
    with the same (closest) cost we take the one whose hop shares are closest to 40/30/30."""
    tr = split == 0
    sc = score[tr]
    cuts = np.concatenate([np.unique(np.round(sc, 9)), [np.inf]])
    n1, n2, n3 = nodes[1][tr], nodes[2][tr], nodes[3][tr]
    best, key = None, None
    for i, t1 in enumerate(cuts):
        for t2 in cuts[i:]:
            hop = route(sc, t1, t2)
            cost = float(np.choose(hop - 1, [n1, n2, n3]).mean())
            shares = np.bincount(hop, minlength=4)[1:] / len(hop)
            k = (round(abs(cost - budget), 9), float(np.abs(shares - DEFAULT_SHARES).sum()))
            if key is None or k < key:
                key, best = k, dict(t1=float(t1), t2=float(t2), train_nodes=cost,
                                    train_shares=[float(x) for x in shares])
    return best


def random_matched(ref_hops, split, seed, salt):
    """Random hops with exactly the same 1/2/3 proportions as ref_hops in EACH split; RNG fixed per seed."""
    rng = np.random.default_rng([seed, salt])
    out = np.zeros_like(ref_hops)
    for k in (0, 1, 2):
        idx = np.where(split == k)[0]
        out[rng.permutation(idx)] = np.sort(ref_hops[idx])  # same multiset of hops, random owners
    return out


# ---------------------------------------------------------------- data on GPU
class Routed:
    """Three block-diagonal unions on the GPU; gather(gids) takes each node's context from its hop's union."""

    def __init__(self):
        self.u = {}
        for h, p in UNION_PATHS.items():
            u = torch.load(p, mmap=True)
            self.u[h] = {k: u[k].to(dev) for k in ("x", "ei", "ptr", "eptr", "center")}
        self.hop = None

    def set_hops(self, hops):
        self.hop = torch.tensor(hops, device=dev)

    def _one(self, U, gids):
        p0 = U["ptr"][gids]
        nc = U["ptr"][gids + 1] - p0
        new_ptr = torch.cumsum(nc, 0) - nc
        node_idx = torch.repeat_interleave(p0 - new_ptr, nc) + torch.arange(int(nc.sum()), device=dev)
        e0 = U["eptr"][gids]
        ec = U["eptr"][gids + 1] - e0
        eid = torch.repeat_interleave(e0 - (torch.cumsum(ec, 0) - ec), ec) + torch.arange(int(ec.sum()), device=dev)
        ei = U["ei"][:, eid] + torch.repeat_interleave(new_ptr, ec)
        return U["x"][node_idx], ei, new_ptr + (U["center"][gids] - p0)

    def gather(self, gids):
        """Returns x, edge_index, center positions and gids in output order."""
        xs, eis, cs, order, off = [], [], [], [], 0
        hg = self.hop[gids]
        for h in (1, 2, 3):
            g = gids[hg == h]
            if len(g) == 0:
                continue
            x, ei, c = self._one(self.u[h], g)
            xs.append(x)
            eis.append(ei + off)
            cs.append(c + off)
            order.append(g)
            off += x.shape[0]
        return torch.cat(xs), torch.cat(eis, 1), torch.cat(cs), torch.cat(order)


class SAGE(nn.Module):
    """L-layer GraphSAGE. L=2 is identical to src.models.classifier_models.GraphSAGEModel."""

    def __init__(self, layers=2, input_dim=165, hidden=64, out=2):
        super().__init__()
        dims = [input_dim] + [hidden] * (layers - 1) + [out]
        self.convs = nn.ModuleList(SAGEConv(dims[i], dims[i + 1]) for i in range(layers))

    def forward(self, x, ei):
        for i, conv in enumerate(self.convs):
            x = conv(x, ei)
            if i < len(self.convs) - 1:
                x = F.dropout(F.relu(x), p=0.5, training=self.training)
        return x


def train_eval(R, y_all, split, seed, layers=2, epochs=100):
    ids = [np.where(split == k)[0] for k in (0, 1, 2)]
    tr, va, te = (torch.tensor(i, device=dev) for i in ids)
    y = torch.tensor(y_all, device=dev)
    seed_all(seed)
    model = SAGE(layers).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)
    cnt = torch.bincount(y[tr], minlength=2).float()
    cw = cnt.sum() / (2.0 * cnt)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    va_b, te_b = R.gather(va), R.gather(te)

    def predict(b):
        model.eval()
        with torch.no_grad():
            x, ei, c, order = b
            p = torch.softmax(model(x, ei)[c], 1)[:, 1]
            return p[torch.argsort(order)].cpu().numpy()   # back to ascending gid order (= ids order)

    yv = y_all[ids[1]]
    best, best_state, best_ep = -1.0, None, -1
    for ep in range(epochs):
        model.train()
        perm = tr[torch.randperm(len(tr), generator=gen).to(dev)]
        for i in range(0, len(perm), 256):
            x, ei, c, order = R.gather(perm[i:i + 256])
            opt.zero_grad()
            F.cross_entropy(model(x, ei)[c], y[order], weight=cw).backward()
            opt.step()
        auc = roc_auc_score(yv, predict(va_b))
        if auc >= best:
            best, best_ep = auc, ep
            best_state = copy.deepcopy(model.state_dict())
    model.load_state_dict(best_state)
    return predict(va_b), predict(te_b), best, best_ep, best_state


def val_threshold(yv, pv):
    """Macro-F1-maximising threshold, chosen on validation only."""
    cands = np.unique(np.quantile(pv, np.linspace(0, 1, 401)))
    f = [f1_score(yv, pv >= t, average="macro") for t in cands]
    return float(cands[int(np.argmax(f))])


def metrics(y_all, split, pv, pt, hops, sizes):
    yv, yt = y_all[split == 1], y_all[split == 2]
    thr = val_threshold(yv, pv)
    te = split == 2
    h = hops[te]
    nodes = np.choose(h - 1, [sizes[1][0][te], sizes[2][0][te], sizes[3][0][te]])
    edges = np.choose(h - 1, [sizes[1][1][te], sizes[2][1][te], sizes[3][1][te]])
    return dict(pr_auc=average_precision_score(yt, pt), roc_auc=roc_auc_score(yt, pt),
                macro_f1=f1_score(yt, pt >= thr, average="macro"), f1_threshold=thr,
                avg_nodes=float(nodes.mean()), avg_edges=float(edges.mean()),
                hop1=float((h == 1).mean()), hop2=float((h == 2).mean()), hop3=float((h == 3).mean()))


def dump_json(obj, path):
    Path(path).write_text(json.dumps(obj, indent=2, default=float))
