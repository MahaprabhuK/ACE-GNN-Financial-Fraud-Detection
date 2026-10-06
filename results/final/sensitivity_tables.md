# ACE-GNN Sensitivity & Ablation Analysis Tables

> **Note:** All tables report exact stored metric values from past experimental evaluations without retraining.

## 1. Weight Sensitivity Analysis (5 Fixed Random Seeds: 42, 123, 456, 789, 2024)
*Caption: Evaluated across 5 random seeds for GraphSAGE and GCN. GAT was not evaluated in weight sensitivity experiments and is marked missing. GraphSAGE achieved its peak mean PR-AUC of **0.3669 ± 0.0313** at 0.60/0.40 degree/density weighting.*

| Degree / Density Weights | Recalibrated ($T_1, T_2$) | Hop Routing (1H / 2H / 3H) | Avg Nodes | GraphSAGE PR-AUC | GraphSAGE F1 | GCN PR-AUC | GCN F1 | GAT Status |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.50/0.50 | (0.90, 0.95) | 25.6% / 32.0% / 42.5% | 8.25 | **0.3530 ± 0.0917** | 0.4057 ± 0.0329 | 0.2849 ± 0.0513 | 0.2540 ± 0.0186 | Missing (Not evaluated) |
| 0.60/0.40 | (0.88, 0.94) | 25.6% / 32.0% / 42.5% | 8.25 | **0.3669 ± 0.0313** | 0.4121 ± 0.0305 | 0.2837 ± 0.0388 | 0.2528 ± 0.0288 | Missing (Not evaluated) |
| 0.70/0.30 | (0.86, 0.93) | 25.6% / 32.0% / 42.5% | 8.25 | **0.3467 ± 0.0790** | 0.4006 ± 0.0427 | 0.2549 ± 0.0442 | 0.2523 ± 0.0300 | Missing (Not evaluated) |
| 0.80/0.20 | (0.84, 0.92) | 25.6% / 32.0% / 42.5% | 8.25 | **0.3212 ± 0.0717** | 0.3764 ± 0.0693 | 0.2649 ± 0.0541 | 0.2476 ± 0.0178 | Missing (Not evaluated) |

## 2. Threshold Sensitivity Analysis (Single Seed Post-Hoc GCN Benchmark)
*Caption: Evaluated on single-seed post-hoc GCN checkpoints. Shows impact of threshold boundaries on hop distribution, context size, and detection performance.*

| Configuration Name | $T_1$ | $T_2$ | 1-Hop (%) | 2-Hop (%) | 3-Hop (%) | Avg Nodes | Avg Edges | ROC-AUC | PR-AUC | F1 | Precision | Recall | Latency (ms) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Current Static (0.30, 0.60) | 0.3000 | 0.6000 | 91.41% | 5.31% | 3.28% | 3.31 | 2.22 | 0.9279 | 0.9154 | 0.8504 | 0.8308 | 0.8710 | 4.65 ms |
| Lower Fixed (0.15, 0.30) | 0.1500 | 0.3000 | 45.53% | 45.88% | 8.59% | 5.73 | 4.63 | 0.9336 | 0.9221 | 0.8551 | 0.8331 | 0.8783 | 3.93 ms |
| Ultra-Low (0.10, 0.20) | 0.1000 | 0.2000 | 45.53% | 36.31% | 18.16% | 5.87 | 4.65 | 0.9337 | 0.9225 | 0.8553 | 0.8322 | 0.8798 | 5.91 ms |
| Train P33/P66 (0.09, 0.16) | 0.0851 | 0.1613 | 39.39% | 35.75% | 24.86% | 6.31 | 4.94 | 0.9338 | 0.9230 | 0.8561 | 0.8324 | 0.8812 | 4.18 ms |
| Train P25/P75 (0.08, 0.23) | 0.0837 | 0.2303 | 31.28% | 51.47% | 17.25% | 6.62 | 5.51 | 0.9319 | 0.9202 | 0.8537 | 0.8317 | 0.8768 | 4.00 ms |

## 3. Complexity-Score Formulation Ablation (Single Seed GCN Benchmark)
*Caption: Single-seed ablation comparing degree-only, degree+density, degree+time, and full ACE complexity formulations.*

> **FLAGGED INCONSISTENCY:** `Degree-Only` and `Degree + Density` produce **100% identical hop routing** (0.0% 1-hop, 45.53% 2-hop, 54.47% 3-hop) and identical subgraph sizes (`avg_nodes` = 8.91, `avg_edges` = 7.29), yet their stored evaluation metrics differ significantly (Degree-Only PR-AUC = 0.9272 vs Degree+Density PR-AUC = 0.9473). This discrepancy indicates separate model training runs or inconsistent random initialization.

| Complexity Variant | $T_1$ | $T_2$ | 1-Hop (%) | 2-Hop (%) | 3-Hop (%) | Avg Nodes | Avg Edges | ROC-AUC | PR-AUC | F1 | Precision | Recall | Latency (ms) | Inconsistency Flag |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Degree-Only | 0.0766 | 0.1533 | 0.00% | 45.53% | 54.47% | 8.91 | 7.29 | 0.9327 | 0.9272 | 0.8272 | 0.8957 | 0.7683 | 6.05 ms | **FLAGGED** (Identical routing, different metrics) |
| Degree + Density | 0.0766 | 0.1533 | 0.00% | 45.53% | 54.47% | 8.91 | 7.29 | 0.9445 | 0.9473 | 0.8654 | 0.9042 | 0.8299 | 5.79 ms | **FLAGGED** (Identical routing, different metrics) |
| Degree + Time | 0.0851 | 0.1611 | 39.39% | 34.92% | 25.70% | 6.34 | 4.97 | 0.9053 | 0.8872 | 0.8291 | 0.7997 | 0.8607 | 7.99 ms | None |
| Full ACE (Deg+Dens+Time) | 0.0851 | 0.1613 | 39.39% | 35.75% | 24.86% | 6.31 | 4.94 | 0.9412 | 0.9375 | 0.8623 | 0.8482 | 0.8768 | 8.25 ms | None |

## 4. Feature Masking Robustness Sweep (0% to 100% Missing Features)
*Caption: Robustness comparison across feature masking ratios (0%, 25%, 50%, 75%, 100% zero-masked node features) comparing LightGBM, Full-Graph GCN, and ACE-GNN.*

| Feature Masking Ratio | Masking Pct | LightGBM ROC-AUC | LightGBM PR-AUC | Full-Graph GCN ROC-AUC | Full-Graph GCN PR-AUC | ACE-GNN ROC-AUC | ACE-GNN PR-AUC |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| 0.00 | 0.0% | 0.9971 | 0.9973 | 0.9607 | 0.9611 | 0.9579 | 0.9552 |
| 0.25 | 25.0% | 0.9520 | 0.9558 | 0.9377 | 0.9261 | 0.9326 | 0.9275 |
| 0.50 | 50.0% | 0.8545 | 0.8524 | 0.9089 | 0.8986 | 0.8860 | 0.8643 |
| 0.75 | 75.0% | 0.7351 | 0.7096 | 0.8501 | 0.8050 | 0.7712 | 0.7485 |
| 1.00 | 100.0% | 0.5000 | 0.4763 | 0.4228 | 0.4504 | 0.5023 | 0.4976 |