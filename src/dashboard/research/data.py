"""
Data layer for the Research pages. Everything is read from results/ at runtime; summaries and paired tests
are recomputed from the per-seed CSVs with the same functions that wrote the CSVs (scripts/focused_stats.py),
so a seed filter in the sidebar changes every number consistently.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[3]
FOC = ROOT / "results" / "focused"
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
from focused_stats import METRICS, holm, paired, summarise  # noqa: E402

P = {
    "budget_seed": FOC / "budget_sweep_per_seed.csv",
    "budget_tests": FOC / "budget_sweep_tests.csv",
    "thresholds": FOC / "budget_thresholds.json",
    "depth_seed": FOC / "depth_matched_per_seed.csv",
    "lat": FOC / "latency_v2.csv",
    "lat_deg": FOC / "latency_v2_by_degree.csv",
    "lat_old": FOC / "latency_old_vs_new.csv",
    "env": FOC / "env.json",
    "scores": FOC / "union" / "scores.npz",
    "meta": ROOT / "results" / "v2" / "cv" / "union" / "meta.npz",
}

# one fixed colour per strategy on every page (validated: dataviz validate_palette.js, dark, all-pairs)
COLORS = {"ACE": "#3987e5", "Random-Matched": "#d95926", "Inverse-ACE": "#199e70",
          "Fixed-1": "#c3c2b7", "Fixed-2": "#8f8e86", "Fixed-3": "#5f5e58"}
MARKERS = {"Fixed-1": "circle", "Fixed-2": "square", "Fixed-3": "diamond"}
METRIC_NAMES = {"pr_auc": "PR-AUC", "roc_auc": "ROC-AUC", "macro_f1": "Macro-F1"}
TEXT, TEXT2, GRID = "#f0efec", "#c3c2b7", "rgba(255,255,255,0.08)"


def rel(path):
    return Path(path).relative_to(ROOT).as_posix()


def caption(path, n):
    return f"Source: {rel(path)}, n={n} seeds"


def exists(*keys):
    return all(P[k].exists() for k in keys)


def style(fig, height=460):
    fig.update_layout(height=height, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
                      plot_bgcolor="rgba(0,0,0,0)", font=dict(size=16, color=TEXT),
                      legend=dict(font=dict(size=15, color=TEXT2)), hoverlabel=dict(font_size=15))
    fig.update_xaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(size=14, color=TEXT2))
    fig.update_yaxes(gridcolor=GRID, zerolinecolor=GRID, tickfont=dict(size=14, color=TEXT2))
    return fig


# ------------------------------------------------------------------ budget sweep
def budget_df(seeds=None):
    df = pd.read_csv(P["budget_seed"], dtype={"budget": str})
    return df if seeds is None else df[df.seed.isin(seeds)]


def thresholds():
    return json.loads(P["thresholds"].read_text())


def budget_order():
    return list(thresholds().keys())


def budget_summary(df):
    return summarise(df, ["config", "strategy", "budget"])


def budget_tests(df, family="ACE_vs_Random"):
    """Recompute ACE vs Random (or Inverse) per budget, Holm across budgets within each metric."""
    other = {"ACE_vs_Random": "rand", "ACE_vs_Inverse": "inv"}[family]
    rows = []
    for m in METRICS:
        r = [dict(budget=b, **paired(df, f"ace_{b}", f"{other}_{b}", m)) for b in budget_order()]
        p = np.array([x["p_t"] for x in r], float)
        ok = ~np.isnan(p)
        adj = np.full(len(p), np.nan)
        adj[ok] = holm(p[ok])
        for x, a in zip(r, adj):
            x["p_holm"] = a
            x["significant_holm"] = bool(a < 0.05) if not np.isnan(a) else False
        rows += r
    return pd.DataFrame(rows)


def verdict(row, a="ACE", b="Random-Matched"):
    """Wording rule: 'better' only with a Holm-adjusted significant paired test; otherwise no claim."""
    if row["n"] < 3 or pd.isna(row["p_holm"]):
        return f"too few paired seeds to test (n={row['n']})"
    if row["significant_holm"]:
        side = a if row["delta"] > 0 else b
        return (f"{side} is significantly higher (Δ = {row['delta']:+.4f}, 95% CI [{row['ci_lo']:+.4f}, "
                f"{row['ci_hi']:+.4f}], Holm p = {row['p_holm']:.3g}, n={row['n']})")
    return (f"no significant difference (Δ = {row['delta']:+.4f}, 95% CI [{row['ci_lo']:+.4f}, {row['ci_hi']:+.4f}], "
            f"Holm p = {row['p_holm']:.3g}, n={row['n']})")


def budget_callout(tests, metric="pr_auc", a="ACE", b="Random-Matched"):
    t = tests[tests.metric == metric]
    untested = t[t.p_holm.isna()].budget.tolist()
    t = t[t.p_holm.notna()]
    win = t[t.significant_holm & (t.delta > 0)].budget.tolist()
    lose = t[t.significant_holm & (t.delta < 0)].budget.tolist()
    ns = t[~t.significant_holm].budget.tolist()
    name = METRIC_NAMES[metric]
    parts = []
    if not len(t):
        return f"{a} vs {b} on {name}: no budget could be tested yet (fewer than 3 paired seeds)."
    parts.append(f"{a} has significantly higher {name} than {b} at budget(s) {', '.join(win)}." if win
                 else f"There is no budget at which {a} has significantly higher {name} than {b}.")
    if lose:
        parts.append(f"{b} has significantly higher {name} at budget(s) {', '.join(lose)}.")
    if ns:
        n = int(t.n.min()) if len(t) else 0
        parts.append(f"No significant difference (Holm-adjusted, n={n} seeds) at budget(s) {', '.join(ns)}.")
    if untested:
        parts.append(f"Not testable yet (fewer than 3 paired seeds) at budget(s) {', '.join(untested)}.")
    return " ".join(parts)


# ------------------------------------------------------------------ depth
DEPTH_TESTS = [("L3_h3", "fixed3"), ("L3_ace", "ace_default"), ("L1_h1", "fixed1"), ("fixed3", "fixed2"), ("L3_h3", "fixed2")]


def depth_df(seeds=None):
    df = pd.read_csv(P["depth_seed"])
    return df if seeds is None else df[df.seed.isin(seeds)]


def depth_tests(df):
    rows = []
    for m in METRICS:
        r = [paired(df, a, b, m) for a, b in DEPTH_TESTS]
        p = np.array([x["p_t"] for x in r], float)
        ok = ~np.isnan(p)
        adj = np.full(len(p), np.nan)
        adj[ok] = holm(p[ok])
        for x, q in zip(r, adj):
            x["p_holm"] = q
            x["significant_holm"] = bool(q < 0.05) if not np.isnan(q) else False
        rows += r
    return pd.DataFrame(rows)


def depth_callout(tests, metric="pr_auc"):
    r = tests[(tests.metric == metric) & (tests.a == "L3_h3") & (tests.b == "fixed3")]
    if not len(r):
        return "Depth-matched results not available yet."
    r = r.iloc[0]
    return (f"{METRIC_NAMES[metric]}, three layers on 3-hop context vs two layers on the same context: "
            + verdict(r, "3 layers", "2 layers") + ".")


# ------------------------------------------------------------------ head to head
def head_to_head(df, ref="ace_default"):
    rows = [paired(df, c, ref, m) for m in METRICS for c in df.config.unique() if c != ref]
    out = pd.DataFrame(rows)
    out["p_holm"] = np.nan
    for m in METRICS:
        idx = out.index[(out.metric == m) & out.p_t.notna()]
        out.loc[idx, "p_holm"] = holm(out.loc[idx, "p_t"].values)
    out["significant_holm"] = out.p_holm < 0.05
    return out


# ------------------------------------------------------------------ routing behaviour
def routing_frame():
    m, s = np.load(P["meta"]), np.load(P["scores"])
    split = np.where(m["ts"] <= 34, "train", np.where(m["ts"] <= 40, "val", "test"))
    return pd.DataFrame(dict(txId=m["ids"], time_step=m["ts"], split=split, C=s["C"], degree=s["deg"],
                             density=s["dens"], label=m["y"]))


def route_hops(C, t1, t2):
    """Hop per node via the real router function (select_hops_threshold), vectorised."""
    from src.ace.temporal_adaptive_context_corrected import select_hops_threshold
    return np.vectorize(lambda c: select_hops_threshold(c, t1=t1, t2=t2))(C)


def rgba(hex_color, alpha):
    h = hex_color.lstrip("#")
    return f"rgba({int(h[0:2], 16)},{int(h[2:4], 16)},{int(h[4:6], 16)},{alpha})"


# ------------------------------------------------------------------ findings (auto-generated text)
def findings():
    """Plain-language findings built only from result files. Returns list of (heading, [sentences])."""
    out = []
    if exists("budget_seed", "thresholds"):
        df = budget_df()
        n = df.seed.nunique()
        S = budget_summary(df).set_index("config")
        T = budget_tests(df, "ACE_vs_Random")
        I = budget_tests(df, "ACE_vs_Inverse")
        H = head_to_head(df)
        s = [budget_callout(T, m) for m in METRICS]
        s.append("Score direction check: " + budget_callout(I, "pr_auc", "ACE", "Inverse-ACE"))
        if {"ace_default", "fixed3"} <= set(S.index):
            a, f = S.loc["ace_default"], S.loc["fixed3"]
            r = H[(H.metric == "pr_auc") & (H.a == "fixed3")].iloc[0]
            s.append(f"At its default thresholds ACE uses {a.avg_nodes_mean:.2f} context nodes per test transaction vs "
                     f"{f.avg_nodes_mean:.2f} for Fixed-3 ({1 - a.avg_nodes_mean / f.avg_nodes_mean:.1%} fewer). "
                     "PR-AUC, Fixed-3 vs ACE: " + verdict(r, "Fixed-3", "ACE") + ".")
        out.append((f"Budget sweep (GraphSAGE, n={n} seeds, {len(budget_order())} budgets)", s))
    if exists("depth_seed"):
        d = depth_df()
        out.append((f"Depth-matched layers (n={d.seed.nunique()} seeds)", [depth_callout(depth_tests(d), m) for m in METRICS]))
    if exists("lat", "lat_deg"):
        L = pd.read_csv(P["lat"]).set_index("strategy")
        B = pd.read_csv(P["lat_deg"])
        s = ["Median end-to-end latency per transaction: " +
             ", ".join(f"{k} {v:.3f} ms" for k, v in L.e2e_ms_median.items()) + "."]
        hub = B[B.bucket == "hub (top 1%)"].set_index("strategy")
        if len(hub):
            s.append("Hub transactions (top 1% degree), p95 end-to-end: " +
                     ", ".join(f"{k} {v:.3f} ms" for k, v in hub.e2e_ms_p95.items()) +
                     ". These are single-run timings on one machine; no significance test is applied to them.")
        if "ACE" in L.index:
            s.append(f"ACE's routing step (score incl. 1-hop density) takes a median {L.loc['ACE', 'route_ms_median']:.3f} ms "
                     f"({L.loc['ACE', 'route_ms_median'] / L.loc['ACE', 'e2e_ms_median']:.0%} of its end-to-end median)"
                     + (f"; on hub transactions it takes {hub.loc['ACE', 'route_ms_median']:.3f} ms vs extraction "
                        f"{hub.loc['ACE', 'extract_ms_median']:.3f} ms." if "ACE" in hub.index else "."))
        out.append(("Cost & latency", s))
    e2 = ROOT / "results" / "v2" / "e2_summary.csv"
    if e2.exists():
        E = pd.read_csv(e2).set_index("variant")
        graph = E.drop(index="mlp")
        top = graph.pr_auc_mean.idxmax()
        s = [f"A node-only MLP reached PR-AUC {E.loc['mlp', 'pr_auc_mean']:.4f} ± {E.loc['mlp', 'pr_auc_sd']:.4f} "
             f"(n={int(E.loc['mlp', 'n_seeds'])}); the highest mean PR-AUC among the graph variants was "
             f"{graph.loc[top, 'pr_auc_mean']:.4f} ({top})."]
        c2 = ROOT / "results" / "v2" / "e2_contrasts.csv"
        if c2.exists():
            C = pd.read_csv(c2).set_index("contrast")
            if "ace vs mlp" in C.index:
                r = C.loc["ace vs mlp"]
                s.append(f"ACE vs MLP in that run: PR-AUC Δ = {r.pr_diff:+.4f} (Holm p = {r.holm_p_pr:.3g}), "
                         f"ROC-AUC Δ = {r.roc_diff:+.4f} (Holm p = {r.holm_p_roc:.3g}).")
        out.append(("Context for the claims (earlier corrected-protocol run, results/v2/e2_summary.csv)", s))
    out.append(("Not tested / limitations", [
        "One dataset (Elliptic). The earlier YelpChi numbers come from the pre-fix pipeline and are unverified.",
        "One backbone in the focused runs (GraphSAGE); GCN and GAT were not re-run.",
        "C(v) is heavily tied (degree 1/2/3 with zero density covers most nodes), so only a few context budgets are "
        "reachable by ACE; budgets were set to reachable points and Inverse-ACE costs only approximately match.",
        "Random-Matched matches ACE's hop proportions, not its cost; realised node counts are shown on every chart.",
        "Contexts keep the 10 highest-degree neighbours in the radius (not hop-faithful) and message passing follows "
        "edge direction, so a 3-hop context with 2 layers mostly changes which neighbours are kept.",
    ] + ([_power_sentence()] if exists("budget_seed", "thresholds") else [])))
    return out


def _mde():
    T = budget_tests(budget_df(), "ACE_vs_Random")
    t = T[(T.metric == "pr_auc") & T.sd_diff.notna()]
    return (2.8 * float(t.sd_diff.median()) / np.sqrt(int(t.n.min()))) if len(t) else np.nan


def headline_answers():
    """The study's main questions answered in plain words, built only from the result files.
    Returns dicts: question, short (2-5 word answer), detail (one or two sentences), tone (good/bad/neutral), page.
    The 'significant' wording follows the same Holm-adjusted rule as verdict()."""
    out = []
    if exists("budget_seed", "thresholds"):
        df = budget_df()
        n = df.seed.nunique()
        T = budget_tests(df, "ACE_vs_Random")
        t = T[(T.metric == "pr_auc") & T.p_holm.notna()]
        wins = t[t.significant_holm & (t.delta > 0)].budget.tolist()
        losses = t[t.significant_holm & (t.delta < 0)].budget.tolist()
        mde = _mde()
        if not wins and not losses:
            short, tone = "No measurable difference", "neutral"
            detail = (f"At all {len(t)} context sizes tested ({n} training runs each), ACE's routing was not "
                      f"significantly better or worse than random routing with the same mix of depths "
                      f"(PR-AUC). Differences smaller than about {mde:.2f} PR-AUC cannot be ruled out.")
        elif wins and not losses:
            short, tone = f"Yes, at {len(wins)} of {len(t)} sizes", "good"
            detail = (f"ACE was significantly better than random routing at context size(s) {', '.join(wins)} "
                      f"and not significantly different at the others ({n} training runs each, PR-AUC).")
        else:
            short, tone = "Mixed", "neutral"
            detail = (f"ACE was significantly better at {', '.join(wins) or 'no'} size(s) and significantly worse at "
                      f"{', '.join(losses)} ({n} training runs each, PR-AUC).")
        out.append(dict(question="Does ACE's routing beat random routing?", short=short, detail=detail, tone=tone,
                        page="sweep"))

        S = budget_summary(df).set_index("config")
        H = head_to_head(df)
        if {"ace_default", "fixed3"} <= set(S.index):
            a, f = S.loc["ace_default"], S.loc["fixed3"]
            red = 1 - a.avg_nodes_mean / f.avg_nodes_mean
            r = H[(H.metric == "pr_auc") & (H.a == "fixed3")].iloc[0]
            same = not r.significant_holm
            out.append(dict(
                question="Does ACE read less of the graph?",
                short=f"Yes, {red:.0%} smaller neighbourhood" if red > 0 else "No",
                detail=(f"ACE looks at {a.avg_nodes_mean:.1f} transactions per prediction against "
                        f"{f.avg_nodes_mean:.1f} for a fixed 3-hop neighbourhood"
                        + (", with no significant change in accuracy (PR-AUC "
                           f"{a.pr_auc_mean:.3f} vs {f.pr_auc_mean:.3f})." if same else
                           f"; accuracy differs significantly (PR-AUC {a.pr_auc_mean:.3f} vs {f.pr_auc_mean:.3f}).")),
                tone="good" if red > 0 and same else "neutral", page="sweep"))

    if exists("depth_seed"):
        d = depth_df()
        r = depth_tests(d)
        r = r[(r.metric == "pr_auc") & (r.a == "L3_h3") & (r.b == "fixed3")]
        if len(r):
            r = r.iloc[0]
            Sd = summarise(d, ["config"]).set_index("config")
            lo, hi = Sd.loc["fixed3", "pr_auc_mean"], Sd.loc["L3_h3", "pr_auc_mean"]
            if r.significant_holm and r.delta > 0:
                short, tone = f"A third layer: +{r.delta:.3f} PR-AUC", "good"
                detail = (f"Giving the model a third message-passing layer on 3-hop neighbourhoods raised PR-AUC "
                          f"from {lo:.3f} to {hi:.3f} (significant, {r.n} training runs). This is larger than any "
                          "difference between routing strategies.")
            else:
                short, tone = "No significant change", "neutral"
                detail = f"A third layer changed PR-AUC from {lo:.3f} to {hi:.3f}, which is not significant (n={r.n})."
            out.append(dict(question="What improved accuracy the most?", short=short, detail=detail, tone=tone,
                            page="depth"))

    if exists("lat", "lat_deg"):
        L = pd.read_csv(P["lat"]).set_index("strategy")
        B = pd.read_csv(P["lat_deg"])
        hub = B[B.bucket == "hub (top 1%)"].set_index("strategy")
        a, f = L.loc["ACE", "e2e_ms_median"], L.loc["Fixed-3", "e2e_ms_median"]
        ah, fh = hub.loc["ACE", "e2e_ms_median"], hub.loc["Fixed-3", "e2e_ms_median"]
        rh = hub.loc["ACE", "route_ms_median"]
        if ah > fh * 1.1:
            short, tone = "No, slower on busy accounts", "bad"
        elif a < f * 0.9:
            short, tone = "Yes", "good"
        else:
            short, tone = "About the same", "neutral"
        out.append(dict(
            question="Is ACE faster?", short=short, tone=tone, page="latency",
            detail=(f"Typical transaction: ACE {a:.1f} ms vs fixed 3-hop {f:.1f} ms. The busiest 1% of transactions: "
                    f"ACE {ah:.1f} ms vs {fh:.1f} ms, because computing ACE's routing score for them takes "
                    f"{rh:.1f} ms on its own. Measured on one laptop GPU.")))
    return out


def _power_sentence():
    T = budget_tests(budget_df(), "ACE_vs_Random")
    t = T[(T.metric == "pr_auc") & T.sd_diff.notna()]
    if not len(t):
        return "Power could not be estimated yet."
    sd, n = float(t.sd_diff.median()), int(t.n.min())
    return (f"Power: the median SD of the paired ACE − Random PR-AUC difference is {sd:.4f} across n={n} seeds, so the "
            f"smallest difference detectable with 80% power (α = 0.05, before Holm) is about "
            f"{2.8 * sd / np.sqrt(n):.3f} PR-AUC. Smaller true differences would show as 'no significant difference'.")
