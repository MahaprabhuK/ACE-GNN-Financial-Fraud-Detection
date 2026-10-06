import pandas as pd
import numpy as np
import os
from pathlib import Path

# Paths
ROOT = Path(r"c:\Users\Mahaprabhu K\Studies\DSP\ACE-GNN-Financial-Fraud-Detection")
P3A_CSV = ROOT / "results" / "phase3a" / "multiseed_metrics.csv"
P3B_CSV = ROOT / "results" / "phase3b" / "random_routing_metrics.csv"
FG_CSV = ROOT / "results" / "full_graph_audit" / "full_graph_metrics.csv"
CLASSIFIER_CSV = ROOT / "results" / "classifier_study" / "classifier_study_metrics.csv"
OUTPUT_CSV = ROOT / "results" / "final" / "per_seed_master.csv"

rows = []

# 1. Phase 3A (GCN, GraphSAGE, GAT x Fixed-1, Fixed-3, ACE x 5 seeds)
if P3A_CSV.exists():
    df_p3a = pd.read_csv(P3A_CSV)
    for _, row in df_p3a.iterrows():
        cfg = row["Config"]
        seed = int(row["Seed"])
        
        if "GCN" in cfg:
            arch = "GCN"
            arch_key = "gcn"
        elif "GraphSAGE" in cfg:
            arch = "GraphSAGE"
            arch_key = "sage"
        elif "GAT" in cfg:
            arch = "GAT"
            arch_key = "gat"
        else:
            arch = "Unknown"
            arch_key = "unk"
            
        if "Fixed-1" in cfg:
            method = "Fixed-1"
            method_key = "fixed_1hop"
        elif "Fixed-3" in cfg:
            method = "Fixed-3"
            method_key = "fixed_3hop"
        elif "ACE" in cfg:
            method = "ACE"
            method_key = "ace"
        else:
            method = cfg
            method_key = "unk"
            
        ckpt = f"results/models/phase3a/{arch_key}_{method_key}_seed{seed}.pt"
        
        rows.append({
            "architecture": arch,
            "method": method,
            "seed": seed,
            "pr_auc": float(row["PR-AUC"]),
            "roc_auc": float(row["ROC-AUC"]),
            "f1": float(row["F1"]),
            "precision": float(row["Precision"]),
            "recall": float(row["Recall"]),
            "avg_nodes": float(row["Avg Nodes"]),
            "avg_edges": float(row["Avg Edges"]),
            "mean_latency_ms": float(row["Mean E2E Latency (ms)"]),
            "p95_latency_ms": float(row["P95 E2E Latency (ms)"]),
            "checkpoint_path": ckpt
        })

# 2. Phase 3B (GCN, GraphSAGE, GAT x Random-matched x 5 seeds)
if P3B_CSV.exists():
    df_p3b = pd.read_csv(P3B_CSV)
    for _, row in df_p3b.iterrows():
        cfg = row["Config"]
        seed = int(row["Seed"])
        
        if "GCN" in cfg:
            arch = "GCN"
            arch_key = "gcn"
        elif "GraphSAGE" in cfg:
            arch = "GraphSAGE"
            arch_key = "sage"
        elif "GAT" in cfg:
            arch = "GAT"
            arch_key = "gat"
        else:
            arch = "Unknown"
            arch_key = "unk"
            
        method = "Random-matched"
        ckpt = f"results/models/phase3b/{arch_key}_random_seed{seed}.pt"
        
        rows.append({
            "architecture": arch,
            "method": method,
            "seed": seed,
            "pr_auc": float(row["PR-AUC"]),
            "roc_auc": float(row["ROC-AUC"]),
            "f1": float(row["F1"]),
            "precision": float(row["Precision"]),
            "recall": float(row["Recall"]),
            "avg_nodes": float(row["Avg Nodes"]),
            "avg_edges": float(row["Avg Edges"]),
            "mean_latency_ms": float(row["Mean E2E Latency (ms)"]),
            "p95_latency_ms": float(row["P95 E2E Latency (ms)"]),
            "checkpoint_path": ckpt
        })

# 3. Full-Graph GCN Audit (5 seeds)
if FG_CSV.exists():
    df_fg = pd.read_csv(FG_CSV)
    for _, row in df_fg.iterrows():
        seed = int(row["Seed"])
        ckpt = f"results/models/full_graph_audit/full_graph_gcn_seed{seed}.pt"
        
        rows.append({
            "architecture": "GCN",
            "method": "Full-graph",
            "seed": seed,
            "pr_auc": float(row["PR-AUC"]),
            "roc_auc": float(row["ROC-AUC"]),
            "f1": float(row["F1"]),
            "precision": float(row["Precision"]),
            "recall": float(row["Recall"]),
            "avg_nodes": float(row["Test Snapshot Nodes"]),
            "avg_edges": float(row["Test Snapshot Edges"]),
            "mean_latency_ms": float(row["Mean Per-Tx Infer Latency (ms)"]),
            "p95_latency_ms": float(row["Mean Per-Tx Infer Latency (ms)"]), # P95 same as mean for snapshot amortization
            "checkpoint_path": ckpt
        })

# 4. MLP and Fixed-2 from classifier study
if CLASSIFIER_CSV.exists():
    df_cs = pd.read_csv(CLASSIFIER_CSV)
    for _, row in df_cs.iterrows():
        method_str = str(row["Method"])
        if "MLP" in method_str:
            rows.append({
                "architecture": "MLP",
                "method": "Node-only",
                "seed": 42,
                "pr_auc": float(row["PR-AUC"]),
                "roc_auc": float(row["ROC-AUC"]),
                "f1": float(row["F1"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "avg_nodes": float(row["Average Nodes"]),
                "avg_edges": float(row["Average Edges"]),
                "mean_latency_ms": float(row["Mean E2E Latency (ms)"]),
                "p95_latency_ms": float(row["P95 E2E Latency (ms)"]),
                "checkpoint_path": "results/models/classifier_study/mlp_node_only.pt"
            })
        elif "Fixed-2" in method_str:
            if "GCN" in method_str:
                arch = "GCN"
                arch_key = "gcn"
            elif "GraphSAGE" in method_str:
                arch = "GraphSAGE"
                arch_key = "sage"
            elif "GAT" in method_str:
                arch = "GAT"
                arch_key = "gat"
            else:
                continue
            rows.append({
                "architecture": arch,
                "method": "Fixed-2",
                "seed": 42,
                "pr_auc": float(row["PR-AUC"]),
                "roc_auc": float(row["ROC-AUC"]),
                "f1": float(row["F1"]),
                "precision": float(row["Precision"]),
                "recall": float(row["Recall"]),
                "avg_nodes": float(row["Average Nodes"]),
                "avg_edges": float(row["Average Edges"]),
                "mean_latency_ms": float(row["Mean E2E Latency (ms)"]),
                "p95_latency_ms": float(row["P95 E2E Latency (ms)"]),
                "checkpoint_path": f"results/models/classifier_study/{arch_key}_fixed_2hop.pt"
            })

df_master = pd.DataFrame(rows)

# Sort logically
method_order = {"Fixed-1": 1, "Fixed-2": 2, "Fixed-3": 3, "ACE": 4, "Random-matched": 5, "Full-graph": 6, "Node-only": 7}
df_master["method_sort"] = df_master["method"].map(method_order)
df_master = df_master.sort_values(by=["architecture", "method_sort", "seed"]).drop(columns=["method_sort"])

# Save
OUTPUT_CSV.parent.mkdir(parents=True, exist_ok=True)
df_master.to_csv(OUTPUT_CSV, index=False)
print(f"Saved master CSV to {OUTPUT_CSV} with {len(df_master)} rows.")
