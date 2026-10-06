import pandas as pd
import numpy as np
from pathlib import Path

CSV_PATH = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection\results\final\per_seed_master.csv")
df = pd.read_csv(CSV_PATH)

print("=== 1. COLUMN HEADERS ===")
print(list(df.columns))

print("\n=== 2. FIRST 8 ROWS ===")
print(df.head(8).to_string())

print("\n=== 3. ROW COUNTS PER (ARCHITECTURE, METHOD) ===")
counts = df.groupby(["architecture", "method"]).size().reset_index(name="row_count")
print(counts.to_string(index=False))

print("\n=== 4. SANITY CHECK: PR-AUC MEANS PER (ARCHITECTURE, METHOD) ===")
expected_means = {
    ("GCN", "Fixed-1"): 0.2802,
    ("GCN", "Fixed-3"): 0.2921,
    ("GCN", "ACE"): 0.2965,
    ("GCN", "Random-matched"): 0.2768,
    ("GraphSAGE", "Fixed-1"): 0.3800,
    ("GraphSAGE", "Fixed-3"): 0.4070,
    ("GraphSAGE", "ACE"): 0.3977,
    ("GraphSAGE", "Random-matched"): 0.4380,
    ("GAT", "Fixed-1"): 0.3463,
    ("GAT", "Fixed-3"): 0.3205,
    ("GAT", "ACE"): 0.3082,
    ("GAT", "Random-matched"): 0.3399,
}

mismatches = []
for (arch, method), exp_val in expected_means.items():
    sub = df[(df["architecture"] == arch) & (df["method"] == method)]
    if len(sub) == 0:
        print(f"MISSING: ({arch}, {method}) has 0 rows!")
        mismatches.append((arch, method, exp_val, None, "Missing rows"))
    else:
        calc_mean = sub["pr_auc"].mean()
        diff = abs(calc_mean - exp_val)
        status = "MATCH" if diff <= 1e-4 else "MISMATCH"
        print(f"[{status}] ({arch}, {method}): Calculated Mean = {calc_mean:.6f} | Expected = {exp_val:.4f} | Diff = {diff:.6f}")
        if diff > 1e-4:
            mismatches.append((arch, method, exp_val, calc_mean, diff))

if not mismatches:
    print("\nSANITY CHECK PASSED: All 12 key configuration PR-AUC means match expected values within 1e-4!")
else:
    print("\nSANITY CHECK FAILED for mismatches:", mismatches)

print("\n=== 5. MISSING ROWS AUDIT ===")
all_seeds = [42, 123, 456, 789, 2024]
required_combos = [
    ("GCN", "Fixed-1"), ("GCN", "Fixed-3"), ("GCN", "ACE"), ("GCN", "Random-matched"),
    ("GraphSAGE", "Fixed-1"), ("GraphSAGE", "Fixed-3"), ("GraphSAGE", "ACE"), ("GraphSAGE", "Random-matched"),
    ("GAT", "Fixed-1"), ("GAT", "Fixed-3"), ("GAT", "ACE"), ("GAT", "Random-matched"),
    ("MLP", "Node-only"),
    ("GCN", "Full-graph"),
    ("GCN", "Fixed-2"), ("GraphSAGE", "Fixed-2"), ("GAT", "Fixed-2")
]

missing_items = []
for arch, method in required_combos:
    present_seeds = df[(df["architecture"] == arch) & (df["method"] == method)]["seed"].tolist()
    missing_seeds = [s for s in all_seeds if s not in present_seeds]
    if missing_seeds:
        reason = "Phase 2 single-seed run (Phase 3A multi-seed matrix did not include this setup)" if method in ["Node-only", "Fixed-2"] else "Not executed"
        print(f"({arch}, {method}): Missing seeds {missing_seeds} -- Reason: {reason}")
        missing_items.append((arch, method, missing_seeds, reason))

if not missing_items:
    print("Zero missing rows across all 5 seeds for all required configurations.")
