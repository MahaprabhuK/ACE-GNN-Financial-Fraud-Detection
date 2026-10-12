r"""
Analysis for the fresh-seed confirmation (results/v2/cv/PREREG_CONFIRM.md) and generator of
every number/table used in paper/final_ieee_submission.tex.

    python src/evaluation/run_v2_confirm_analysis.py            # needs confirmation runs
    python src/evaluation/run_v2_confirm_analysis.py --explore-only

Writes:
  results/v2/cv/confirm_per_seed.csv, explore_per_seed.csv, CONFIRM_REPORT.md
  paper/generated/tables.tex   (\input by the paper; tables + \newcommand numbers)
  paper/figures/cost_vs_prauc.png
"""
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from src.evaluation.run_v2_ace_cv import FOLDS, UNION, PRED, CV  # noqa: E402

F_GRID = [0.05, 0.10, 0.20, 0.30, 0.40, 0.60, 0.80, 1.00]
W_GRID = [0.25, 0.50, 0.75]
KNEE_TOL = 0.005
EXISTING = ["bidir_paper_h1", "fixed3", "random_matched", "ace"]
CASCADES = {"casc_ace": "ace", "casc_mlp": "mlp_ctrl", "casc_random": "random_matched"}
LABEL = {"mlp": "MLP (node only)", "bidir_paper_h1": "GNN, Fixed-1", "fixed3": "GNN, Fixed-3",
         "random_matched": "GNN, Random-matched", "ace": "GNN, ACE context",
         "best_existing": "Best GNN (val.-selected)", "casc_mlp": "Cascade, MLP 2nd opinion",
         "casc_random": "Cascade, Random-matched GNN", "casc_ace": "\\textbf{ACE cascade (ours)}"}
ORDER = ["mlp", "bidir_paper_h1", "fixed3", "random_matched", "ace", "best_existing",
         "casc_mlp", "casc_random", "casc_ace"]
PAPER = ROOT / "paper"
(PAPER / "generated").mkdir(exist_ok=True)


def ecdf(ref):
    s = np.sort(ref)
    return lambda x: np.searchsorted(s, x, side="right") / len(s)


def cascade(pm, pg, ref_m, ref_g, thr, w):
    rm, rg = ecdf(ref_m)(pm), ecdf(ref_g)(pg)
    esc = pm >= thr
    s = rm.copy()
    s[esc] = (1 - w) * rm[esc] + w * rg[esc]
    return s, esc


def evaluate(seeds_by_fold):
    y = np.load(UNION / "meta.npz")["y"]
    ctx = {v: np.diff(torch.load(UNION / f"{v}.pt", mmap=True)["ptr"].numpy()) for v in EXISTING}
    ctx["mlp_ctrl"] = np.ones(len(y))
    rows, choices = [], []
    for f, seeds in seeds_by_fold.items():
        P = {v: {s: np.load(PRED / f"{v}_f{f}_s{s}.npz") for s in seeds} for v in ["mlp", "mlp_ctrl"] + EXISTING}
        vi, ti = P["mlp"][seeds[0]]["val_idx"], P["mlp"][seeds[0]]["test_idx"]
        yv, yt = y[vi], y[ti]
        vpr = {v: np.mean([average_precision_score(yv, P[v][s]["val_p"]) for s in seeds]) for v in EXISTING}
        best = max(vpr, key=vpr.get)
        knee = {}
        for name, par in CASCADES.items():
            grid = []
            for fr in F_GRID:
                for w in W_GRID:
                    prs = []
                    for s in seeds:
                        pm, pg = P["mlp"][s]["val_p"], P[par][s]["val_p"]
                        thr = np.quantile(pm, 1 - fr) if fr < 1 else -np.inf
                        prs.append(average_precision_score(yv, cascade(pm, pg, pm, pg, thr, w)[0]))
                    grid.append((fr, w, float(np.mean(prs))))
            top = max(g[2] for g in grid)
            knee[name] = sorted([g for g in grid if g[2] >= top - KNEE_TOL], key=lambda g: (g[0], -g[2]))[0][:2]
            choices.append(dict(fold=f, policy=name, f=knee[name][0], w=knee[name][1], best_existing=best))
        for s in seeds:
            def rec(pol, sc, nodes, gnn):
                o = np.argsort(-sc)
                rows.append(dict(fold=f, seed=s, policy=pol, pr_auc=average_precision_score(yt, sc),
                                 roc_auc=roc_auc_score(yt, sc), p_at_100=float(yt[o[:100]].mean()),
                                 nodes=nodes, gnn_frac=gnn))
            rec("mlp", P["mlp"][s]["test_p"], 1.0, 0.0)
            for v in EXISTING:
                rec(v, P[v][s]["test_p"], float(ctx[v][ti].mean()), 1.0)
            rec("best_existing", P[best][s]["test_p"], float(ctx[best][ti].mean()), 1.0)
            for name, par in CASCADES.items():
                fr, w = knee[name]
                pm_v = P["mlp"][s]["val_p"]
                thr = np.quantile(pm_v, 1 - fr) if fr < 1 else -np.inf
                sc, esc = cascade(P["mlp"][s]["test_p"], P[par][s]["test_p"], pm_v, P[par][s]["val_p"], thr, w)
                rec(name, sc, float(1 + (ctx[par][ti] * esc).sum() / len(ti)), float(esc.mean()))
    return pd.DataFrame(rows), pd.DataFrame(choices)


def contrasts(df, pairs, one_sided=True):
    cv = df.groupby(["fold", "policy"]).pr_auc.mean().unstack()
    pool = df.pivot_table(index=["fold", "seed"], columns="policy", values="pr_auc")
    out = []
    for a, b in pairs:
        d, dp = cv[a] - cv[b], pool[a] - pool[b]
        t, p = stats.ttest_rel(pool[a], pool[b])
        if one_sided:
            p = p / 2 if t > 0 else 1 - p / 2
        out.append(dict(a=a, b=b, diff=dp.mean(), ci_lo=dp.mean() - stats.t.ppf(0.975, len(dp) - 1) * dp.std(ddof=1) / np.sqrt(len(dp)),
                        ci_hi=dp.mean() + stats.t.ppf(0.975, len(dp) - 1) * dp.std(ddof=1) / np.sqrt(len(dp)),
                        fold_wins=int((d > 0).sum()), n_folds=len(d), unit_wins=int((dp > 0).sum()), n_units=len(dp), p=p))
    return pd.DataFrame(out)


def holm(p):
    order = np.argsort(p)
    adj, run = np.empty(len(p)), 0.0
    for r, i in enumerate(order):
        run = max(run, min(1.0, (len(p) - r) * p[i]))
        adj[i] = run
    return adj


def summary_rows(df):
    # one fold (holdout): spread is across seeds; otherwise across fold means
    fold = df if df.fold.nunique() == 1 else df.groupby(["fold", "policy"]).mean(numeric_only=True).reset_index()
    agg = fold.groupby("policy").agg(pr=("pr_auc", "mean"), sd=("pr_auc", "std"), roc=("roc_auc", "mean"),
                                     p100=("p_at_100", "mean"), nodes=("nodes", "mean"), gnn=("gnn_frac", "mean"))
    lines = []
    for p in ORDER:
        r = agg.loc[p]
        lines.append(f"{LABEL[p]} & {r.pr:.3f} $\\pm$ {r.sd:.3f} & {r.roc:.3f} & {r.p100:.2f} & {r.nodes:.2f} & {100*r.gnn:.0f}\\% \\\\")
        if p in ("mlp", "best_existing"):
            lines.append("\\midrule")
    return "\n".join(lines), agg


def fold_rows(df):
    cv = df.groupby(["fold", "policy"]).pr_auc.mean().unstack()
    cols = ["mlp", "fixed3", "ace", "best_existing", "casc_mlp", "casc_ace"]
    out = []
    for f in cv.index:
        a, b, c = FOLDS[f]
        out.append(f"{f} ({b+1}--{c}) & " + " & ".join(f"{cv.loc[f, p]:.3f}" for p in cols) + " \\\\")
    return "\n".join(out)


def contrast_rows(c, holm_col=None):
    out = []
    for i, r in c.iterrows():
        hp = f"{r[holm_col]:.4f}" if holm_col and not pd.isna(r.get(holm_col)) else "--"
        out.append(f"{LABEL[r.a].replace(chr(92)+'textbf{','').rstrip('}')} vs.\\ {LABEL[r.b]} & {r['diff']:+.3f} "
                   f"[{r.ci_lo:+.3f}, {r.ci_hi:+.3f}] & {r.fold_wins}/{r.n_folds} & {r.unit_wins}/{r.n_units} & "
                   f"{r.p:.4f} & {hp} \\\\")
    return "\n".join(out)


def figure(agg, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(3.4, 2.5), dpi=300)
    names = {"mlp": "MLP", "bidir_paper_h1": "Fixed-1", "fixed3": "Fixed-3", "random_matched": "Random",
             "ace": "ACE GNN", "casc_mlp": "Casc. MLP", "casc_random": "Casc. Random", "casc_ace": "ACE cascade"}
    for p, lab in names.items():
        r = agg.loc[p]
        hi = p == "casc_ace"
        ax.scatter(r.nodes, r.pr, s=28 if hi else 16, color="#c0392b" if hi else ("#2c6fbb" if p.startswith("casc") else "#555555"),
                   zorder=3, marker="*" if hi else "o")
        ax.annotate(lab, (r.nodes, r.pr), fontsize=6, xytext=(3, -8) if p == "casc_random" else (3, 2), textcoords="offset points")
    ax.set_xscale("log")
    ax.set_xlabel("Nodes processed per transaction (log)", fontsize=7)
    ax.set_ylabel("PR-AUC (mean of folds)", fontsize=7)
    ax.tick_params(labelsize=6)
    ax.grid(alpha=0.3, lw=0.5)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--explore-only", action="store_true")
    a = ap.parse_args()
    explore, ch_e = evaluate({f: [42, 123, 456] for f in range(1, 6)})
    hold, ch_h = evaluate({0: [42, 123, 456, 789, 2024]})
    explore.to_csv(CV / "explore_per_seed.csv", index=False)
    hold.to_csv(CV / "holdout_per_seed.csv", index=False)
    tex = []
    num = {}
    e_rows, e_agg = summary_rows(explore)
    h_rows, h_agg = summary_rows(hold)
    tex += ["% generated by src/evaluation/run_v2_confirm_analysis.py -- do not edit by hand",
            "\\newcommand{\\TabExploreRows}{" + e_rows + "}",
            "\\newcommand{\\TabHoldoutRows}{" + h_rows + "}",
            "\\newcommand{\\TabExploreFolds}{" + fold_rows(explore) + "}"]
    ce = contrasts(explore, [("ace", "fixed3"), ("ace", "random_matched"), ("casc_ace", "casc_random")], one_sided=False)
    tex.append("\\newcommand{\\TabExploreContrasts}{" + contrast_rows(ce) + "}")
    for k, r in e_agg.iterrows():
        num[f"E{k}"] = r
    pairs = [("casc_ace", "mlp"), ("casc_ace", "best_existing"), ("casc_ace", "casc_mlp")]
    if not a.explore_only:
        conf, ch_c = evaluate({f: [789, 2024, 3000] for f in range(1, 6)})
        conf.to_csv(CV / "confirm_per_seed.csv", index=False)
        ch_c.to_csv(CV / "confirm_choices.csv", index=False)
        c_rows, c_agg = summary_rows(conf)
        cc = contrasts(conf, pairs)
        cc["holm"] = holm(cc.p.values)
        cc["confirmed"] = (cc.holm < 0.05) & (cc.fold_wins >= 4)
        sec = contrasts(conf, [("casc_ace", "casc_random"), ("ace", "fixed3"), ("ace", "random_matched")], one_sided=False)
        hc = contrasts(hold, pairs, one_sided=False)
        tex += ["\\newcommand{\\TabConfirmRows}{" + c_rows + "}",
                "\\newcommand{\\TabConfirmFolds}{" + fold_rows(conf) + "}",
                "\\newcommand{\\TabConfirmContrasts}{" + contrast_rows(cc, "holm") + "}",
                "\\newcommand{\\TabConfirmSecondary}{" + contrast_rows(sec) + "}",
                "\\newcommand{\\TabHoldoutContrasts}{" + contrast_rows(hc) + "}"]
        for i, r in cc.iterrows():
            tag = ["One", "Two", "Three"][i]
            tex += [f"\\newcommand{{\\H{tag}Diff}}{{{r['diff']:+.3f}}}", f"\\newcommand{{\\H{tag}Holm}}{{{r.holm:.3f}}}",
                    f"\\newcommand{{\\H{tag}Folds}}{{{r.fold_wins}/5}}",
                    f"\\newcommand{{\\H{tag}Verdict}}{{{'confirmed' if r.confirmed else 'not confirmed'}}}"]
        cr = c_agg.loc["casc_ace"]
        tex += [f"\\newcommand{{\\CascPR}}{{{cr.pr:.3f}}}", f"\\newcommand{{\\CascNodes}}{{{cr.nodes:.2f}}}",
                f"\\newcommand{{\\CascGNN}}{{{100*cr.gnn:.0f}\\%}}", f"\\newcommand{{\\MlpPR}}{{{c_agg.loc['mlp'].pr:.3f}}}",
                f"\\newcommand{{\\FixThreePR}}{{{c_agg.loc['fixed3'].pr:.3f}}}",
                f"\\newcommand{{\\FixThreeNodes}}{{{c_agg.loc['fixed3'].nodes:.2f}}}",
                f"\\newcommand{{\\BestGnnPR}}{{{c_agg.loc['best_existing'].pr:.3f}}}",
                f"\\newcommand{{\\BestGnnNodes}}{{{c_agg.loc['best_existing'].nodes:.2f}}}",
                f"\\newcommand{{\\CascRandDiff}}{{{sec.iloc[0]['diff']:+.3f}}}",
                f"\\newcommand{{\\CascRandP}}{{{sec.iloc[0].p:.2f}}}"]
        figure(c_agg, PAPER / "figures" / "cost_vs_prauc.png")
        L = ["# Fresh-seed confirmation report", "", "Protocol: `PREREG_CONFIRM.md`. Seeds 789, 2024, 3000 on folds 1–5.", "",
             "## Summary (mean of fold means)", "", c_agg.round(4).to_markdown(), "",
             "## Pre-registered hypotheses (one-sided paired t over 15 fold×seed units, Holm; confirmed = Holm<0.05 and ≥4/5 folds)", "",
             cc.round(4).to_markdown(index=False), "", "## Secondary (two-sided)", "", sec.round(4).to_markdown(index=False), "",
             "## Per-fold choices", "", ch_c.to_markdown(index=False), "",
             "## Paper holdout (seeds 42,123,456,789,2024)", "", hc.round(4).to_markdown(index=False)]
        (CV / "CONFIRM_REPORT.md").write_text("\n".join(L), encoding="utf-8")
        print("\n".join(L))
    (PAPER / "generated" / "tables.tex").write_text("\n".join(tex) + "\n", encoding="utf-8")
    print(e_agg.round(4).to_string())
    print(ce.round(4).to_string())


if __name__ == "__main__":
    main()
