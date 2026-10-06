import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")

# 1. Weight Sensitivity Data
ws_metrics = pd.read_csv(ROOT / "results" / "weight_sensitivity" / "weight_sensitivity_metrics.csv")
ws_thresh = pd.read_csv(ROOT / "results" / "weight_sensitivity" / "weight_sensitivity_thresholds.csv")

print("=== WEIGHT SENSITIVITY SUMMARY ===")
ws_summary = []
for (bb, wdeg, wdens), group in ws_metrics.groupby(["Backbone", "w_degree", "w_density"]):
    t1 = group["T1_P40"].iloc[0]
    t2 = group["T2_P70"].iloc[0]
    p1 = group["Test 1Hop Pct"].iloc[0]
    p2 = group["Test 2Hop Pct"].iloc[0]
    p3 = group["Test 3Hop Pct"].iloc[0]
    nodes = group["Avg Nodes"].mean()
    pr_mean = group["PR-AUC"].mean()
    pr_std = group["PR-AUC"].std()
    f1_mean = group["F1"].mean()
    f1_std = group["F1"].std()
    
    ws_summary.append({
        "Backbone": bb,
        "Weights": f"{wdeg:.2f}/{wdens:.2f}",
        "T1": t1,
        "T2": t2,
        "Hop_1_2_3_Pct": f"{p1:.1f}% / {p2:.1f}% / {p3:.1f}%",
        "Avg_Nodes": round(nodes, 2),
        "PR_AUC": f"{pr_mean:.4f} ± {pr_std:.4f}",
        "F1": f"{f1_mean:.4f} ± {f1_std:.4f}",
        "raw_pr": pr_mean
    })

df_ws_sum = pd.DataFrame(ws_summary)
print(df_ws_sum.to_string(index=False))

# Confirm GraphSAGE at 0.60/0.40
sage_06_04 = df_ws_sum[(df_ws_sum["Backbone"] == "GraphSAGE") & (df_ws_sum["Weights"] == "0.60/0.40")]["raw_pr"].values[0]
print(f"\nCONFIRMATION: GraphSAGE best PR-AUC at 0.60/0.40 is {sage_06_04:.4f} (~0.3669)")

# 2. Threshold Sensitivity Data
ts_df = pd.read_csv(ROOT / "results" / "threshold_sensitivity" / "threshold_sensitivity.csv")
print("\n=== THRESHOLD SENSITIVITY ===")
print(ts_df.to_string(index=False))

# 3. Complexity Score Ablation Data
ab_metrics = pd.read_csv(ROOT / "results" / "ablation_complexity" / "ablation_metrics.csv")
ab_routing = pd.read_csv(ROOT / "results" / "ablation_complexity" / "ablation_routing.csv")
ab_merged = pd.merge(ab_routing, ab_metrics, on=["variant", "variant_key"])
print("\n=== COMPLEXITY ABLATION ===")
print(ab_merged[["variant", "threshold_1", "threshold_2", "pct_1hop", "pct_2hop", "pct_3hop", "avg_nodes", "pr_auc", "roc_auc", "f1"]].to_string(index=False))

# 4. Feature Masking Data
mask_df = pd.read_csv(ROOT / "results" / "ace_ablation" / "extended_masking_metrics.csv")
print("\n=== FEATURE MASKING ===")
print(mask_df.to_string(index=False))
