"""
Phase 1: budget-controlled ACE vs Random-Matched vs Inverse-ACE, plus Fixed-1/2/3 anchors (GraphSAGE, 2 layers).

    python scripts/run_budget_sweep.py plan                  # calibrate + freeze thresholds (train split only)
    python scripts/run_budget_sweep.py run --shard 0 --nshards 2
    python scripts/run_budget_sweep.py stats                 # per-seed merge, summary, paired tests

Per budget B (target mean context nodes on TRAIN):
  ace_B   hop from C(v) (degree+density score, low C = hub -> 1 hop), thresholds on the path
          p1 = 0.4 s, p2 = 0.7 s of the training C distribution, s chosen so train cost ~ B
  rand_B  random hops with ACE_B's exact 1/2/3 proportions in each split, RNG fixed per (seed, budget)
  inv_B   same rule on -C (hubs -> deep), its own thresholds calibrated to the same train budget B
"default" uses the original thresholds T1 = 0.86, T2 = 0.93.
Thresholds are frozen in results/focused/budget_thresholds.json before any model is trained.
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focused_common import (BUDGETS, DEFAULT_T, FOC, SEEDS, Routed, calibrate, context_sizes, dump_json,  # noqa: E402
                            load_meta, metrics, random_matched, route, train_eval)

THR = FOC / "budget_thresholds.json"
PRED, CKPT = FOC / "preds", FOC / "ckpt"


def bname(b):
    return "default" if b == "default" else f"{b:g}"


def plan():
    M, S = load_meta(), context_sizes()
    nodes = {h: S[h][0] for h in S}
    out = {}
    for bi, b in enumerate(BUDGETS):
        if b == "default":
            hop = route(M["C"], *DEFAULT_T)
            tr = M["split"] == 0
            cost = float(np.choose(hop[tr] - 1, [nodes[1][tr], nodes[2][tr], nodes[3][tr]]).mean())
            ace = dict(t1=DEFAULT_T[0], t2=DEFAULT_T[1], train_nodes=cost,
                       train_shares=[float((hop[tr] == k).mean()) for k in (1, 2, 3)])
            target = cost
        else:
            ace = calibrate(M["C"], M["split"], nodes, b)
            target = ace["train_nodes"]   # inverse is matched to the cost ACE actually reached
        inv = calibrate(-M["C"], M["split"], nodes, target)
        out[bname(b)] = dict(index=bi, target_train_nodes=target, ace=ace, inverse=inv)
    dump_json(out, THR)
    for k, v in out.items():
        print(k, "ACE", round(v["ace"]["train_nodes"], 3), "INV", round(v["inverse"]["train_nodes"], 3))


def configs(M):
    """All Phase 1 configs: name -> (hops for seed, layers)."""
    T = __import__("json").loads(THR.read_text())
    C, split = M["C"], M["split"]
    n = len(C)
    cfg = {"fixed1": (lambda s: np.full(n, 1), 2), "fixed2": (lambda s: np.full(n, 2), 2),
           "fixed3": (lambda s: np.full(n, 3), 2)}
    for b, t in T.items():
        ace = route(C, t["ace"]["t1"], t["ace"]["t2"])
        inv = route(-C, t["inverse"]["t1"], t["inverse"]["t2"])
        cfg[f"ace_{b}"] = (lambda s, h=ace: h, 2)
        cfg[f"inv_{b}"] = (lambda s, h=inv: h, 2)
        cfg[f"rand_{b}"] = (lambda s, h=ace, i=t["index"]: random_matched(h, split, s, 100 + i), 2)
    return cfg


def run(cfg, csv, shard, nshards):
    """Seed-major order so an interrupted run still has every config for the finished seeds."""
    PRED.mkdir(exist_ok=True)
    CKPT.mkdir(exist_ok=True)
    M, S = load_meta(), context_sizes()
    rows = pd.read_csv(csv).to_dict("records") if csv.exists() else []
    done = {(r["config"], int(r["seed"])) for r in rows}
    R = Routed()
    for si, seed in enumerate(SEEDS):
        if si % nshards != shard:
            continue
        for name, (hop_fn, layers) in cfg.items():
            if (name, seed) in done:
                continue
            t0 = time.time()
            hops = hop_fn(seed)
            R.set_hops(hops)
            pv, pt, bv, be, state = train_eval(R, M["y"], M["split"], seed, layers=layers)
            np.savez_compressed(PRED / f"{name}_s{seed}.npz", val_p=pv, test_p=pt, hops=hops.astype(np.int8))
            torch.save(state, CKPT / f"{name}_s{seed}.pt")
            r = dict(config=name, seed=seed, layers=layers, best_val_roc=bv, best_epoch=be,
                     **metrics(M["y"], M["split"], pv, pt, hops, S), secs=round(time.time() - t0, 1))
            rows.append(r)
            pd.DataFrame(rows).to_csv(csv, index=False)
            print(f"{name} s{seed}: PR {r['pr_auc']:.4f} ROC {r['roc_auc']:.4f} nodes {r['avg_nodes']:.2f} "
                  f"({r['secs']}s)", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["plan", "run", "stats"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "plan":
        plan()
    elif a.cmd == "run":
        run(configs(load_meta()), FOC / f"budget_runs_shard{a.shard}.csv", a.shard, a.nshards)
    else:
        from focused_stats import budget_stats
        budget_stats()


if __name__ == "__main__":
    main()
