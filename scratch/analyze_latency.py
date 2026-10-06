import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
P3A_CSV = ROOT / "results" / "phase3a" / "multiseed_metrics.csv"
CS_CSV = ROOT / "results" / "classifier_study" / "classifier_study_metrics.csv"

df_p3a = pd.read_csv(P3A_CSV)
df_cs = pd.read_csv(CS_CSV)

print("=== Phase 3A Multi-Seed Latency Breakdown (Mean over 5 seeds) ===")
cols = ["Config", "Mean Context Time (ms)", "Mean Data Prep Time (ms)", "Mean Model Infer Time (ms)", "Mean E2E Latency (ms)", "P95 E2E Latency (ms)"]

grouped = df_p3a.groupby("Config")[cols[1:]].mean().reset_index()
print(grouped.to_string(index=False))

print("\n=== Phase 2 Classifier Study Latency Breakdown (Seed 42) ===")
print(df_cs[["Method", "Mean Context Time (ms)", "Mean Data Prep Time (ms)", "Mean Model Infer Time (ms)", "Mean E2E Latency (ms)", "P95 E2E Latency (ms)"]].to_string(index=False))
