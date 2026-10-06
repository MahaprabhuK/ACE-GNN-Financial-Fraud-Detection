import pandas as pd
import numpy as np
import scipy.stats as stats
from pathlib import Path

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
MASTER_CSV = ROOT / "results" / "final" / "per_seed_master.csv"
OUT_CSV = ROOT / "results" / "final" / "paired_tests.csv"
OUT_MD = ROOT / "results" / "final" / "paired_tests.md"
OUT_TEX = ROOT / "results" / "final" / "paired_tests_latex.tex"
OUT_TEX_ALT = ROOT / "results" / "final" / "paired_tests.tex"

LEARNED_CSV = ROOT / "results" / "final" / "learned_router.csv"

df_master = pd.read_csv(MASTER_CSV)
if LEARNED_CSV.exists():
    df_learned = pd.read_csv(LEARNED_CSV)
else:
    df_learned = None

SEEDS = [42, 123, 456, 789, 2024]
architectures = ["GCN", "GraphSAGE", "GAT"]
metrics = ["pr_auc", "f1"]

# Define all comparison pairs: (Arm1_method, Arm2_method, comparison_label, comparison_type)
comparison_pairs = [
    # ACE vs Baselines
    ("ACE", "Fixed-3", "ACE vs Fixed-3", "Primary"),
    ("ACE", "Random-matched", "ACE vs Random-matched", "Primary"),
    ("ACE", "Fixed-2", "ACE vs Fixed-2", "Supplementary"),
    ("ACE", "Fixed-1", "ACE vs Fixed-1", "Supplementary"),
    # MLP Comparisons per Architecture
    ("ACE", "MLP", "ACE vs MLP", "MLP Comparison"),
    ("Fixed-3", "MLP", "Fixed-3 vs MLP", "MLP Comparison"),
    ("Fixed-2", "MLP", "Fixed-2 vs MLP", "MLP Comparison"),
    ("Random-matched", "MLP", "Random-matched vs MLP", "MLP Comparison"),
    # Learned Router Comparisons (GraphSAGE)
    ("ACE", "Learned Router (Variant A)", "ACE vs Learned-VarA", "Learned Router"),
    ("ACE", "Learned Router (Variant B)", "ACE vs Learned-VarB", "Learned Router"),
    ("Learned Router (Variant A)", "Random-matched", "Learned-VarA vs Random", "Learned Router"),
    ("Learned Router (Variant B)", "Random-matched", "Learned-VarB vs Random", "Learned Router"),
]


def get_arm_rows(arch, method):
    if method == "MLP":
        return df_master[(df_master["architecture"] == "MLP") & (df_master["method"] == "Node-only")].sort_values("seed")
    elif method.startswith("Learned Router"):
        if df_learned is None:
            return None
        return df_learned[(df_learned["architecture"] == arch) & (df_learned["method"] == method)].sort_values("seed")
    else:
        return df_master[(df_master["architecture"] == arch) & (df_master["method"] == method)].sort_values("seed")

results = []

for arch in architectures:
    for metric in metrics:
        for arm1_m, arm2_m, comp_label, comp_type in comparison_pairs:
            if comp_type == "Learned Router" and arch != "GraphSAGE":
                continue
            
            arm1_rows = get_arm_rows(arch, arm1_m)
            arm2_rows = get_arm_rows(arch, arm2_m)
            
            if arm1_rows is None or arm2_rows is None or len(arm1_rows) == 0 or len(arm2_rows) == 0:
                continue

            assert list(arm1_rows["seed"]) == SEEDS, f"Arm1 {arm1_m} seeds for {arch} do not match {SEEDS}"
            assert list(arm2_rows["seed"]) == SEEDS, f"Arm2 {arm2_m} seeds for {arch} do not match {SEEDS}"
            
            vals_arm1 = arm1_rows[metric].values
            vals_arm2 = arm2_rows[metric].values
            deltas = vals_arm1 - vals_arm2
            
            mean_arm1 = float(np.mean(vals_arm1))
            mean_arm2 = float(np.mean(vals_arm2))
            mean_delta = float(np.mean(deltas))
            std_delta = float(np.std(deltas, ddof=1))
            
            t_stat, p_val = stats.ttest_rel(vals_arm1, vals_arm2)
            cohen_d = mean_delta / std_delta if std_delta != 0 else 0.0
            
            t_crit = stats.t.ppf(0.975, df=4)
            se_delta = std_delta / np.sqrt(5)
            ci_lower = mean_delta - t_crit * se_delta
            ci_upper = mean_delta + t_crit * se_delta
            
            seed_deltas_str = "[" + ", ".join([f"{d:+.4f}" for d in deltas]) + "]"
            
            results.append({
                "architecture": arch,
                "metric": metric,
                "comparison_type": comp_type,
                "comparison": comp_label,
                "mean_arm1": mean_arm1,
                "mean_arm2": mean_arm2,
                "mean_delta": mean_delta,
                "per_seed_deltas": seed_deltas_str,
                "t_statistic": float(t_stat),
                "p_value": float(p_val),
                "cohens_d": float(cohen_d),
                "ci_lower": float(ci_lower),
                "ci_upper": float(ci_upper)
            })

df_res = pd.DataFrame(results)
OUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df_res.to_csv(OUT_CSV, index=False)

# Efficiency side table
eff_rows = []
for arch in architectures:
    ace_rows = df_master[(df_master["architecture"] == arch) & (df_master["method"] == "ACE")]
    f3_rows = df_master[(df_master["architecture"] == arch) & (df_master["method"] == "Fixed-3")]
    
    ace_nodes_mean, ace_nodes_std = ace_rows["avg_nodes"].mean(), ace_rows["avg_nodes"].std(ddof=1)
    f3_nodes_mean, f3_nodes_std = f3_rows["avg_nodes"].mean(), f3_rows["avg_nodes"].std(ddof=1)
    nodes_red_pct = (f3_nodes_mean - ace_nodes_mean) / f3_nodes_mean * 100.0
    
    ace_lat_mean, ace_lat_std = ace_rows["mean_latency_ms"].mean(), ace_rows["mean_latency_ms"].std(ddof=1)
    f3_lat_mean, f3_lat_std = f3_rows["mean_latency_ms"].mean(), f3_rows["mean_latency_ms"].std(ddof=1)
    lat_red_pct = (f3_lat_mean - ace_lat_mean) / f3_lat_mean * 100.0
    
    eff_rows.append({
        "architecture": arch,
        "f3_nodes": f"{f3_nodes_mean:.2f} ± {f3_nodes_std:.2f}",
        "ace_nodes": f"{ace_nodes_mean:.2f} ± {ace_nodes_std:.2f}",
        "nodes_pct_red": f"{nodes_red_pct:.1f}%",
        "f3_latency_ms": f"{f3_lat_mean:.2f} ± {f3_lat_std:.2f}",
        "ace_latency_ms": f"{ace_lat_mean:.2f} ± {ace_lat_std:.2f}",
        "latency_pct_red": f"{lat_red_pct:.1f}%"
    })

df_eff = pd.DataFrame(eff_rows)

# Generate Markdown
md_content = r"""# Exploratory Paired Significance Tests (N=5 Seeds)

> **NOTE:** All statistical tests reported below are **exploratory** paired t-tests across $N=5$ fixed random seeds (42, 123, 456, 789, 2024), **uncorrected for multiple comparisons**. With $N=5$, sample size is small and statistical power is limited.

## 1. Paired Metric Comparisons (Detection Efficacy & MLP Control)

| Architecture | Metric | Type | Comparison | Mean Arm 1 | Mean Arm 2 | Mean Delta ($\Delta$) | 5 Per-Seed Deltas ($\Delta_s$) | $t$-Statistic | $p$-Value | Cohen's $d_z$ | 95% CI of $\Delta$ |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

for _, r in df_res.iterrows():
    sig_str = " *" if r["p_value"] < 0.05 else ""
    md_content += f"| {r['architecture']} | `{r['metric']}` | {r['comparison_type']} | {r['comparison']} | {r['mean_arm1']:.4f} | {r['mean_arm2']:.4f} | {r['mean_delta']:+.4f} | `{r['per_seed_deltas']}` | {r['t_statistic']:+.3f} | {r['p_value']:.4f}{sig_str} | {r['cohens_d']:+.3f} | [{r['ci_lower']:+.4f}, {r['ci_upper']:+.4f}] |\n"

md_content += """

## 2. Computational Efficiency Side Table (ACE vs Fixed-3)

| Architecture | Fixed-3 Avg Nodes | ACE Avg Nodes | Node Reduction (%) | Fixed-3 Mean Latency (ms) | ACE Mean Latency (ms) | Latency Reduction (%) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
"""

for _, r in df_eff.iterrows():
    md_content += f"| {r['architecture']} | {r['f3_nodes']} | {r['ace_nodes']} | {r['nodes_pct_red']} | {r['f3_latency_ms']} | {r['ace_latency_ms']} | {r['latency_pct_red']} |\n"

with open(OUT_MD, "w", encoding="utf-8") as f:
    f.write(md_content)

# Generate LaTeX (IEEE-style)
tex_content = r"""\begin{table}[htbp]
\caption{Exploratory Paired Significance Tests ($N=5$ seeds, uncorrected) and Efficiency Comparisons}
\label{tab:paired_tests}
\centering
\begin{tabular}{lllrrrcc}
\hline
\textbf{Arch} & \textbf{Metric} & \textbf{Comparison} & \textbf{Mean Arm 1} & \textbf{Mean Arm 2} & \textbf{Mean $\Delta$} & \textbf{$p$-value} & \textbf{Cohen's $d_z$} \\
\hline
"""

for _, r in df_res.iterrows():
    p_str = f"{r['p_value']:.4f}"
    if r["p_value"] < 0.05:
        p_str += r"^{*}"
    tex_content += f"{r['architecture']} & {r['metric'].upper()} & {r['comparison']} & {r['mean_arm1']:.4f} & {r['mean_arm2']:.4f} & {r['mean_delta']:+.4f} & {p_str} & {r['cohens_d']:+.3f} \\\\\n"

tex_content += r"""\hline
\end{tabular}
\end{table}
"""

with open(OUT_TEX, "w", encoding="utf-8") as f:
    f.write(tex_content)
with open(OUT_TEX_ALT, "w", encoding="utf-8") as f:
    f.write(tex_content)

print("Updated paired significance tests successfully.")
