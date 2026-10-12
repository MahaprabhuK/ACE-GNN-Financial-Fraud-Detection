"""
Phase 2: depth-matched layers (GraphSAGE). Does the third hop get used at all?

    python scripts/run_depth_matched.py run --shard 0 --nshards 2
    python scripts/run_depth_matched.py stats

New runs (same seeds, protocol and eval code as Phase 1):
  L1_h1      1 layer on 1-hop contexts
  L3_h3      3 layers on 3-hop contexts
  L3_ace     3 layers on ACE contexts (default thresholds 0.86 / 0.93)
Reused from Phase 1 (identical code path, 2 layers): fixed1 (L2_h1), fixed2 (L2_h2), fixed3 (L2_h3), ace_default (L2_ace).
"""
import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focused_common import DEFAULT_T, FOC, load_meta, route  # noqa: E402
from run_budget_sweep import run  # noqa: E402


def configs(M):
    n = len(M["C"])
    ace = route(M["C"], *DEFAULT_T)
    return {"L1_h1": (lambda s: np.full(n, 1), 1),
            "L3_h3": (lambda s: np.full(n, 3), 3),
            "L3_ace": (lambda s: ace, 3)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "stats"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--nshards", type=int, default=1)
    a = ap.parse_args()
    if a.cmd == "run":
        run(configs(load_meta()), FOC / f"depth_runs_shard{a.shard}.csv", a.shard, a.nshards)
    else:
        from focused_stats import depth_stats
        depth_stats()


if __name__ == "__main__":
    main()
