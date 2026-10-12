"""
Generate paper/generated/routing_numbers.tex: every result number in paper/ace_routing_ieee.tex is a macro
computed here from results/focused/*.csv (and results/v2/e2_summary.csv for context), using the same functions
as the dashboard (src/dashboard/research/data.py). Do not edit the generated file by hand;
scripts/check_paper_numbers.py recomputes every macro and fails on any difference.

    python scripts/make_routing_numbers.py
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.dashboard.research import data as D  # noqa: E402

OUT = ROOT / "paper" / "generated" / "routing_numbers.tex"
BUDGET_LABEL = {"default": "default"}


def tex(s):
    """Unicode from the shared verdict templates -> LaTeX."""
    rep = {"Δ": r"$\Delta$", "±": r"$\pm$", "−": "--", "≤": r"$\le$", "≥": r"$\ge$", "%": r"\%",
           "α": r"$\alpha$", "×": r"$\times$"}
    for a, b in rep.items():
        s = s.replace(a, b)
    return s


def pm(m, s, d=3):
    return f"{m:.{d}f} $\\pm$ {s:.{d}f}"


def p_fmt(p):
    return "--" if p is None or (isinstance(p, float) and np.isnan(p)) else (f"{p:.3f}" if p >= 0.001 else "$<$0.001")


def build_macros():
    M = {}
    df = D.budget_df()
    S = D.budget_summary(df).set_index("config")
    T = D.budget_tests(df, "ACE_vs_Random")
    I = D.budget_tests(df, "ACE_vs_Inverse")
    H = D.head_to_head(df)
    thr = D.thresholds()
    order = D.budget_order()
    seeds = sorted(df.seed.unique())
    M["NSeeds"] = str(len(seeds))
    M["SeedList"] = ", ".join(str(s) for s in seeds)
    M["NBudgets"] = str(len(order))
    depth_only = 0
    if D.P["depth_seed"].exists():
        dd = D.depth_df()
        depth_only = int((~dd.config.isin(df.config)).sum())
    M["NRuns"] = str(len(df) + depth_only)

    # score ties (training split)
    R = D.routing_frame()
    tr = R[R.split == "train"]
    vc = tr.C.round(6).value_counts(normalize=True)
    for name, c in [("TieA", 0.93), ("TieB", 0.86), ("TieC", 0.79)]:
        M[name] = f"{100 * vc.get(round(c, 6), 0):.1f}"
    M["TieTop"] = f"{100 * sum(vc.get(round(c, 6), 0) for c in (0.93, 0.86, 0.79)):.1f}"
    M["NDistinctC"] = str(R.C.round(9).nunique())
    d = thr["default"]["ace"]
    M["DefTOne"], M["DefTTwo"] = f"{d['t1']:.2f}", f"{d['t2']:.2f}"
    M["DefShareOne"], M["DefShareTwo"], M["DefShareThree"] = (f"{100 * x:.1f}" for x in d["train_shares"])

    # budget table
    rows = []
    for b in order:
        def g(cfg, col):
            return S.loc[cfg, col] if cfg in S.index else np.nan
        t = T[(T.metric == "pr_auc") & (T.budget == b)].iloc[0]
        lab = "default" if b == "default" else f"{float(thr[b]['ace']['train_nodes']):.2f}"
        rows.append(" & ".join([
            lab,
            f"{g(f'ace_{b}', 'avg_nodes_mean'):.2f}", pm(g(f"ace_{b}", "pr_auc_mean"), g(f"ace_{b}", "pr_auc_sd")),
            f"{g(f'rand_{b}', 'avg_nodes_mean'):.2f}", pm(g(f"rand_{b}", "pr_auc_mean"), g(f"rand_{b}", "pr_auc_sd")),
            f"{g(f'inv_{b}', 'avg_nodes_mean'):.2f}", pm(g(f"inv_{b}", "pr_auc_mean"), g(f"inv_{b}", "pr_auc_sd")),
            f"{t.delta:+.3f} [{t.ci_lo:+.3f}, {t.ci_hi:+.3f}]", p_fmt(t.p_holm)]) + r" \\")
    M["TabBudgetRows"] = " ".join(rows)

    rows = []
    for f in ["fixed1", "fixed2", "fixed3"]:
        r = S.loc[f]
        rows.append(" & ".join([f"Fixed-{f[-1]}", pm(r.pr_auc_mean, r.pr_auc_sd), pm(r.roc_auc_mean, r.roc_auc_sd),
                                pm(r.macro_f1_mean, r.macro_f1_sd), f"{r.avg_nodes_mean:.2f}",
                                f"{r.avg_edges_mean:.2f}"]) + r" \\")
    r = S.loc["ace_default"]
    rows.append(" & ".join(["ACE (default)", pm(r.pr_auc_mean, r.pr_auc_sd), pm(r.roc_auc_mean, r.roc_auc_sd),
                            pm(r.macro_f1_mean, r.macro_f1_sd), f"{r.avg_nodes_mean:.2f}", f"{r.avg_edges_mean:.2f}"]) + r" \\")
    M["TabAnchorRows"] = " ".join(rows)

    for m, key in [("pr_auc", "PR"), ("roc_auc", "ROC"), ("macro_f1", "Fone")]:
        M[f"SweepVerdict{key}"] = tex(D.budget_callout(T, m))
        M[f"InverseVerdict{key}"] = tex(D.budget_callout(I, m, "ACE", "Inverse-ACE"))
    M["NSigRandPR"] = str(int(T[(T.metric == "pr_auc")].significant_holm.sum()))
    M["NSigInvPR"] = str(int(I[(I.metric == "pr_auc")].significant_holm.sum()))

    a, f3 = S.loc["ace_default"], S.loc["fixed3"]
    M["AceDefNodes"], M["FixThreeNodes"] = f"{a.avg_nodes_mean:.2f}", f"{f3.avg_nodes_mean:.2f}"
    M["FixOneNodes"], M["FixTwoNodes"] = f"{S.loc['fixed1'].avg_nodes_mean:.2f}", f"{S.loc['fixed2'].avg_nodes_mean:.2f}"
    M["AceDefPR"], M["FixThreePR"] = pm(a.pr_auc_mean, a.pr_auc_sd), pm(f3.pr_auc_mean, f3.pr_auc_sd)
    M["NodeReduction"] = f"{100 * (1 - a.avg_nodes_mean / f3.avg_nodes_mean):.1f}"
    hr = H[(H.metric == "pr_auc") & (H.a == "fixed3")].iloc[0]
    M["FixThreeVsAce"] = tex(D.verdict(hr, "Fixed-3", "ACE"))
    for cfg, key in [("fixed1", "FixOne"), ("fixed2", "FixTwo"), ("rand_default", "RandDef")]:
        hr = H[(H.metric == "pr_auc") & (H.a == cfg)].iloc[0]
        M[f"{key}VsAce"] = tex(D.verdict(hr, cfg.replace("fixed", "Fixed-").replace("rand_default", "Random-Matched"), "ACE"))
    M["NSigHeadPR"] = str(int(H[H.metric == "pr_auc"].significant_holm.sum()))
    M["NHeadPR"] = str(int((H.metric == "pr_auc").sum()))
    best = S.pr_auc_mean.idxmax()
    M["BestCfg"], M["BestPR"] = best.replace("_", r"\_"), pm(S.loc[best, "pr_auc_mean"], S.loc[best, "pr_auc_sd"])
    t = T[(T.metric == "pr_auc") & T.sd_diff.notna()]
    if len(t):
        sd, n = float(t.sd_diff.median()), int(t.n.min())
        M["SdDiff"], M["MDE"] = f"{sd:.3f}", f"{2.8 * sd / np.sqrt(n):.3f}"

    # depth
    if D.P["depth_seed"].exists():
        dd = D.depth_df()
        DS = D.summarise(dd, ["config", "layers", "context"]).set_index("config")
        DT = D.depth_tests(dd)
        rows = []
        for cfg in ["L1_h1", "fixed1", "fixed2", "fixed3", "L3_h3", "ace_default", "L3_ace"]:
            if cfg in DS.index:
                r = DS.loc[cfg]
                rows.append(" & ".join([r.context, str(int(r.layers)), pm(r.pr_auc_mean, r.pr_auc_sd),
                                        pm(r.roc_auc_mean, r.roc_auc_sd), pm(r.macro_f1_mean, r.macro_f1_sd),
                                        str(int(r.n_seeds))]) + r" \\")
        M["TabDepthRows"] = " ".join(rows)
        names = {"L3_h3": "3-layer SAGE on 3-hop", "fixed3": "2-layer SAGE on 3-hop", "L3_ace": "3-layer SAGE on ACE",
                 "ace_default": "2-layer SAGE on ACE", "L1_h1": "1-layer SAGE on 1-hop", "fixed1": "2-layer SAGE on 1-hop",
                 "fixed2": "2-layer SAGE on 2-hop"}
        for (a_, b_), key in [(("L3_h3", "fixed3"), "DepthThree"), (("L3_ace", "ace_default"), "DepthAce"),
                              (("L1_h1", "fixed1"), "DepthOne"), (("fixed3", "fixed2"), "ThirdHop"),
                              (("L3_h3", "fixed2"), "DepthThreeVsTwo")]:
            r = DT[(DT.metric == "pr_auc") & (DT.a == a_) & (DT.b == b_)].iloc[0]
            M[f"{key}Verdict"] = tex(D.verdict(r, names[a_], names[b_]))
        for (a_, b_), key in [(("L3_h3", "fixed3"), "DepthThreeROC"), (("L3_ace", "ace_default"), "DepthAceROC")]:
            r = DT[(DT.metric == "roc_auc") & (DT.a == a_) & (DT.b == b_)].iloc[0]
            M[f"{key}Verdict"] = tex(D.verdict(r, names[a_], names[b_]))

    # latency
    if D.P["lat"].exists():
        L = pd.read_csv(D.P["lat"]).set_index("strategy")
        B = pd.read_csv(D.P["lat_deg"])
        env = json.loads(D.P["env"].read_text())
        hub = B[B.bucket == "hub (top 1%)"].set_index("strategy")
        rows = []
        for s in L.index:
            r = L.loc[s]
            rows.append(" & ".join([s, f"{r.e2e_ms_median:.3f}", f"{r.e2e_ms_iqr:.3f}", f"{r.e2e_ms_p95:.3f}",
                                    f"{r.route_ms_median:.3f}", f"{r.extract_ms_median:.3f}", f"{r.forward_ms_median:.3f}",
                                    f"{hub.loc[s, 'e2e_ms_median']:.3f}", f"{hub.loc[s, 'e2e_ms_p95']:.3f}",
                                    f"{r.mean_nodes:.2f}"]) + r" \\")
        M["TabLatRows"] = " ".join(rows)
        M["GPU"] = env["gpu"]
        M["LatN"] = str(env["n_transactions"])
        M["LatHubN"] = str(int(hub["n"].iloc[0]))
        M["LatDegPNinetyNine"] = f"{env['degree_p99']:.0f}"
        M["AceRouteMs"] = f"{L.loc['ACE', 'route_ms_median']:.3f}"
        M["AceRouteShare"] = f"{100 * L.loc['ACE', 'route_ms_median'] / L.loc['ACE', 'e2e_ms_median']:.0f}"
        M["AceEtoE"], M["FixThreeEtoE"] = f"{L.loc['ACE', 'e2e_ms_median']:.3f}", f"{L.loc['Fixed-3', 'e2e_ms_median']:.3f}"
        M["RandEtoE"], M["FixOneEtoE"] = f"{L.loc['Random-Matched', 'e2e_ms_median']:.3f}", f"{L.loc['Fixed-1', 'e2e_ms_median']:.3f}"
        M["AceHubPNF"], M["RandHubPNF"] = f"{hub.loc['ACE', 'e2e_ms_p95']:.3f}", f"{hub.loc['Random-Matched', 'e2e_ms_p95']:.3f}"
        M["FixThreeHubPNF"] = f"{hub.loc['Fixed-3', 'e2e_ms_p95']:.3f}"
        M["AceHubRouteMs"] = f"{hub.loc['ACE', 'route_ms_median']:.3f}"
        M["AceHubExtractMs"] = f"{hub.loc['ACE', 'extract_ms_median']:.3f}"
        M["AceHubEtoE"] = f"{hub.loc['ACE', 'e2e_ms_median']:.3f}"
        M["FixThreeHubEtoE"] = f"{hub.loc['Fixed-3', 'e2e_ms_median']:.3f}"
        M["RandHubEtoE"] = f"{hub.loc['Random-Matched', 'e2e_ms_median']:.3f}"
        M["ForwardShareAce"] = f"{100 * L.loc['ACE', 'forward_ms_median'] / L.loc['ACE', 'e2e_ms_median']:.0f}"

    # context: earlier corrected-protocol run with a node-only MLP (20 seeds)
    e2 = ROOT / "results" / "v2" / "e2_summary.csv"
    if e2.exists():
        E = pd.read_csv(e2).set_index("variant")
        M["MlpPR"] = pm(E.loc["mlp", "pr_auc_mean"], E.loc["mlp", "pr_auc_sd"])
        M["EtwoAcePR"] = pm(E.loc["ace", "pr_auc_mean"], E.loc["ace", "pr_auc_sd"])
        M["EtwoN"] = str(int(E.loc["mlp", "n_seeds"]))
        C = pd.read_csv(ROOT / "results" / "v2" / "e2_contrasts.csv").set_index("contrast").loc["ace vs mlp"]
        M["EtwoPrDiff"], M["EtwoPrHolm"] = f"{C.pr_diff:+.4f}", p_fmt(float(C.holm_p_pr))
        M["EtwoRocDiff"], M["EtwoRocHolm"] = f"{C.roc_diff:+.4f}", p_fmt(float(C.holm_p_roc))
    return M


def main():
    M = build_macros()
    OUT.parent.mkdir(exist_ok=True)
    lines = ["% generated by scripts/make_routing_numbers.py from results/focused -- do not edit by hand"]
    assert all("\n" not in v for v in M.values()), "macro values must be single-line"
    lines += [f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in M.items()]
    OUT.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"wrote {OUT.relative_to(ROOT).as_posix()} ({len(M)} macros)")


if __name__ == "__main__":
    main()
