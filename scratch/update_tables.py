import pandas as pd
import numpy as np
from pathlib import Path

ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
df = pd.read_csv(ROOT / "results" / "final" / "per_seed_master.csv")

rows = []
for arch in ['GCN', 'GraphSAGE', 'GAT']:
    for method in ['Fixed-1', 'Fixed-2', 'Fixed-3', 'ACE']:
        sub = df[(df['architecture'] == arch) & (df['method'] == method)]
        config = f"{arch} + {method}-Hop" if method != 'ACE' else f"{arch} + ACE Adaptive"
        pr_m, pr_s = sub['pr_auc'].mean(), sub['pr_auc'].std(ddof=1)
        roc_m, roc_s = sub['roc_auc'].mean(), sub['roc_auc'].std(ddof=1)
        rec_m, rec_s = sub['recall'].mean(), sub['recall'].std(ddof=1)
        f1_m, f1_s = sub['f1'].mean(), sub['f1'].std(ddof=1)
        lat_m, lat_s = sub['mean_latency_ms'].mean(), sub['mean_latency_ms'].std(ddof=1)
        
        rows.append({
            'Config': config,
            'PR-AUC': f"{pr_m:.4f} ± {pr_s:.4f}",
            'ROC-AUC': f"{roc_m:.4f} ± {roc_s:.4f}",
            'Recall': f"{rec_m:.4f} ± {rec_s:.4f}",
            'F1': f"{f1_m:.4f} ± {f1_s:.4f}",
            'Mean E2E Latency (ms)': f"{lat_m:.4f} ± {lat_s:.4f}"
        })

df_out = pd.DataFrame(rows)
df_out.to_csv(ROOT / "results" / "final" / "tables" / "multiseed_robustness_table.csv", index=False)

md_str = df_out.to_markdown(index=False)
with open(ROOT / "results" / "final" / "tables" / "multiseed_robustness_table.md", 'w', encoding="utf-8") as f:
    f.write(md_str + '\n')

print("Updated multiseed_robustness_table.md and .csv successfully.")
