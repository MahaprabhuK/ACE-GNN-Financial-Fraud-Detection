"""
Statistics for the focused experiments. Reads shard CSVs, writes merged per-seed, summary and test CSVs.

Paired tests are across seeds (same seed = same init / batch order, different context). For each
contrast: mean delta, 95% t-CI, paired t p, Wilcoxon signed-rank p, Cohen's dz = mean/sd (ddof=1),
Holm correction within the stated family. Only seeds present for both arms are paired.
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

sys.path.insert(0, str(Path(__file__).resolve().parent))
from focused_common import BUDGETS, FOC  # noqa: E402

METRICS = ["pr_auc", "roc_auc", "macro_f1"]
COST = ["avg_nodes", "avg_edges", "hop1", "hop2", "hop3"]


def holm(p):
    p = np.asarray(p, float)
    order = np.argsort(p)
    adj = np.empty_like(p)
    run = 0.0
    for rank, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - rank) * p[i]))
        adj[i] = run
    return adj


def paired(df, a, b, metric):
    A = df[df.config == a].set_index("seed")[metric]
    B = df[df.config == b].set_index("seed")[metric]
    s = sorted(set(A.index) & set(B.index))
    d = (A.loc[s] - B.loc[s]).values
    n = len(d)
    out = dict(a=a, b=b, metric=metric, n=n, mean_a=float(A.loc[s].mean()) if n else np.nan,
               mean_b=float(B.loc[s].mean()) if n else np.nan, delta=float(d.mean()) if n else np.nan)
    if n >= 3 and d.std(ddof=1) > 0:
        sd = d.std(ddof=1)
        h = stats.t.ppf(0.975, n - 1) * sd / np.sqrt(n)
        out.update(ci_lo=out["delta"] - h, ci_hi=out["delta"] + h, sd_diff=sd, dz=out["delta"] / sd,
                   p_t=float(stats.ttest_rel(A.loc[s], B.loc[s]).pvalue),
                   p_wilcoxon=float(stats.wilcoxon(d).pvalue), wins_a=int((d > 0).sum()))
    else:
        out.update(ci_lo=np.nan, ci_hi=np.nan, sd_diff=np.nan, dz=np.nan, p_t=np.nan, p_wilcoxon=np.nan,
                   wins_a=int((d > 0).sum()))
    return out


def add_holm(rows, family_cols):
    df = pd.DataFrame(rows)
    df["p_holm"] = np.nan
    df["p_wilcoxon_holm"] = np.nan
    for _, g in df.groupby(family_cols):
        ok = g.p_t.notna()
        df.loc[g.index[ok], "p_holm"] = holm(g.p_t[ok])
        df.loc[g.index[ok], "p_wilcoxon_holm"] = holm(g.p_wilcoxon[ok])
    df["significant_holm"] = df.p_holm < 0.05
    return df


def summarise(df, keys):
    agg = {}
    for m in METRICS + COST + ["best_epoch"]:
        agg[f"{m}_mean"] = (m, "mean")
        agg[f"{m}_sd"] = (m, lambda x: x.std(ddof=1))
    agg["n_seeds"] = ("seed", "nunique")
    return df.groupby(keys, sort=False).agg(**agg).reset_index()


def parse(cfg):
    if cfg.startswith("fixed"):
        return "Fixed-" + cfg[-1], "anchor"
    kind, b = cfg.split("_", 1)
    return {"ace": "ACE", "rand": "Random-Matched", "inv": "Inverse-ACE"}[kind], b


def load_runs(prefix):
    parts = [pd.read_csv(p) for p in sorted(FOC.glob(f"{prefix}_runs_shard*.csv"))]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame()


def budget_stats():
    df = load_runs("budget")
    df[["strategy", "budget"]] = df.config.apply(lambda c: pd.Series(parse(c)))
    df = df.sort_values(["config", "seed"]).reset_index(drop=True)
    df.to_csv(FOC / "budget_sweep_per_seed.csv", index=False)
    summarise(df, ["config", "strategy", "budget"]).to_csv(FOC / "budget_sweep_summary.csv", index=False)

    bnames = ["default" if b == "default" else f"{b:g}" for b in BUDGETS]
    rows = []
    for m in METRICS:
        for b in bnames:
            rows.append(dict(family="ACE_vs_Random", budget=b, **paired(df, f"ace_{b}", f"rand_{b}", m)))
            rows.append(dict(family="ACE_vs_Inverse", budget=b, **paired(df, f"ace_{b}", f"inv_{b}", m)))
    add_holm(rows, ["family", "metric"]).to_csv(FOC / "budget_sweep_tests.csv", index=False)

    # head-to-head: every other config vs ACE at the default thresholds (Page 6)
    rows = [dict(family="vs_ACE_default", budget="", **paired(df, c, "ace_default", m))
            for m in METRICS for c in df.config.unique() if c != "ace_default"]
    add_holm(rows, ["family", "metric"]).to_csv(FOC / "head_to_head_tests.csv", index=False)
    print("budget stats:", len(df), "runs,", df.seed.nunique(), "seeds")


DEPTH_ROWS = {  # config -> (layers, context)
    "L1_h1": (1, "Fixed-1"), "fixed1": (2, "Fixed-1"), "fixed2": (2, "Fixed-2"), "fixed3": (2, "Fixed-3"),
    "L3_h3": (3, "Fixed-3"), "ace_default": (2, "ACE"), "L3_ace": (3, "ACE")}
DEPTH_TESTS = [("L3_h3", "fixed3"), ("L3_ace", "ace_default"), ("L1_h1", "fixed1"),
               ("fixed3", "fixed2"), ("L3_h3", "fixed2")]


def depth_stats():
    b = load_runs("budget")
    d = load_runs("depth")
    df = pd.concat([b[b.config.isin(DEPTH_ROWS)], d], ignore_index=True)
    df["layers"] = df.config.map(lambda c: DEPTH_ROWS[c][0])
    df["context"] = df.config.map(lambda c: DEPTH_ROWS[c][1])
    df = df.sort_values(["config", "seed"]).reset_index(drop=True)
    df.to_csv(FOC / "depth_matched_per_seed.csv", index=False)
    summarise(df, ["config", "layers", "context"]).to_csv(FOC / "depth_matched_summary.csv", index=False)
    rows = [dict(family="depth", **paired(df, a, c, m)) for m in METRICS for a, c in DEPTH_TESTS]
    add_holm(rows, ["family", "metric"]).to_csv(FOC / "depth_matched_tests.csv", index=False)
    print("depth stats:", len(df), "runs")


if __name__ == "__main__":
    budget_stats()
    depth_stats()
