import pandas as pd
import numpy as np
from pathlib import Path
import subprocess

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
MASTER_CSV = ROOT / "results" / "final" / "per_seed_master.csv"

df = pd.read_csv(MASTER_CSV)
print(f"Total rows in per_seed_master.csv: {len(df)}")

f2 = df[df["method"] == "Fixed-2"]
print(f"Fixed-2 total rows: {len(f2)}")
print(f2[["architecture", "seed", "pr_auc", "roc_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "mean_latency_ms"]].to_string())

print("\n" + "="*80)
print("5-SEED FIXED-2-HOP SUMMARY (Mean ± Sample Std, ddof=1)")
print("="*80)
summary = []
for arch in ["GCN", "GraphSAGE", "GAT"]:
    g = f2[f2["architecture"] == arch]
    row = {"architecture": arch, "n_seeds": len(g)}
    for col in ["pr_auc", "roc_auc", "f1", "precision", "recall", "avg_nodes", "avg_edges", "mean_latency_ms", "p95_latency_ms"]:
        m = g[col].mean()
        s = g[col].std(ddof=1)
        row[f"{col}_mean"] = m
        row[f"{col}_std"] = s
        print(f"{arch:10s} | {col:15s}: {m:.4f} ± {s:.4f}")
    summary.append(row)

# Now run paired tests script
print("\n" + "="*80)
print("RUNNING PAIRED TESTS...")
print("="*80)
res = subprocess.run([str(ROOT / ".venv" / "Scripts" / "python.exe"), str(ROOT / "src" / "analysis" / "paired_tests.py")], capture_output=True, text=True)
print("STDOUT:", res.stdout)
print("STDERR:", res.stderr)

# Print the ACE vs Fixed-2 rows from paired_tests.csv
paired_csv = ROOT / "results" / "final" / "paired_tests.csv"
if paired_csv.exists():
    df_p = pd.read_csv(paired_csv)
    ace_f2 = df_p[df_p["comparison"] == "ACE vs Fixed-2"]
    print("\n" + "="*80)
    print("PAIRED TESTS: ACE vs Fixed-2")
    print("="*80)
    print(ace_f2[["architecture", "metric", "mean_arm1", "mean_arm2", "mean_delta", "per_seed_deltas", "t_statistic", "p_value", "cohens_d", "ci_lower", "ci_upper"]].to_string())
