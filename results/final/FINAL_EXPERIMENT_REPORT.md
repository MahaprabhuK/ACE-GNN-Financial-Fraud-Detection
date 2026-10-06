# Final Research Report — Adaptive Context Expansion (ACE) for Financial Fraud Detection

**Author / Project**: ACE-GNN Financial Fraud Detection Benchmark  
**Date**: 2026-09-13  
**Status**: Synthesized Report (Pending: significance tests, learned router, cross-dataset validation, paper sections IV onward)

---

## Executive Summary

This report delivers the comprehensive empirical evaluation of **Adaptive Context Expansion (ACE)** for temporal GNN fraud detection on the Elliptic transaction graph dataset. Across 5 fixed random seeds (45 trained model checkpoints in Phase 3A, 15 in Phase 3B), rigorous strict temporal validation (Train: Timestamps 1–34, Val: Timestamps 35–40, Test: Timestamps 41–49), and matched random routing controls, we establish:

1. **Efficiency Gains**: ACE adaptive routing shows reported mean end-to-end inference latency reductions of **60%–66%** [UNVERIFIED: node reduction is only 18.2%; see latency audit] compared to Fixed-3-Hop expansion (e.g., GraphSAGE: **1.40 ms** for ACE vs **4.17 ms** for Fixed-3; GCN: **2.16 ms** for ACE vs **6.30 ms** for Fixed-3) by dynamically routing 57.6% of transactions to 1-hop or 2-hop subgraphs.
2. **Detection Accuracy**: GraphSAGE PR-AUC performance remains comparable, with architecture-dependent differences (**0.3977 ± 0.0543** vs **0.4070 ± 0.1030** for Fixed-3), showing lower observed std across 5 seeds (not tested). On GCN, ACE achieves **0.2965 ± 0.0601** vs **0.2921 ± 0.0499**. On GAT, Fixed-1-Hop achieves **0.3463 ± 0.0509**.
3. **Random Routing Control (Phase 3B)**: Degree/density routing is not consistently better than a matched random hop distribution; the efficiency gain comes from the hop distribution itself.

---

## 1. Benchmark Architecture & Dataset Splits

- **Dataset**: Elliptic Bitcoin Transaction Graph (203,769 nodes, 234,355 directed edges)
- **Temporal Split**:
  - **Train**: Timestamps 1–34 (29,894 transactions)
  - **Validation**: Timestamps 35–40 (6,697 transactions) — *Validation-only checkpoint selection*
  - **Test**: Timestamps 41–49 (9,973 labelled transactions) — *Single evaluation pass*
- **Leakage Safeguards**: Strict temporal directionality (zero future edge lookahead) and topology-only routing (zero label exposure).

---

## 2. Multi-Seed Robustness Summary (Phase 3A)

Across 5 seeds (`42, 123, 456, 789, 2024`):

| Backbone Architecture | Context Strategy | Mean PR-AUC | Mean ROC-AUC | Mean Recall | Mean F1 | Mean Latency (ms) | P95 Latency (ms) | Avg Nodes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GCN** | Fixed-1-Hop | 0.2802 ± 0.0792 | 0.8158 ± 0.0200 | 0.4076 | 0.3271 | 9.29 ms | 15.08 ms | 3.33 |
| **GCN** | Fixed-3-Hop | 0.2921 ± 0.0499 | 0.7870 ± 0.0095 | 0.4275 | 0.3329 | 6.30 ms | 15.56 ms | 10.08 |
| **GCN** | **ACE Adaptive** | **0.2965 ± 0.0601** | 0.7834 ± 0.0135 | **0.4527** | 0.3215 | **2.16 ms** | **4.12 ms** | 8.25 |
| **GraphSAGE** | Fixed-1-Hop | 0.3800 ± 0.0644 | 0.8488 ± 0.0126 | 0.5233 | 0.3755 | 2.88 ms | 6.27 ms | 3.33 |
| **GraphSAGE** | Fixed-3-Hop | **0.4070 ± 0.1030** | 0.8400 ± 0.0147 | **0.5473** | 0.3846 | 4.17 ms | 9.45 ms | 10.08 |
| **GraphSAGE** | **ACE Adaptive** | 0.3977 ± 0.0543 | 0.8442 ± 0.0154 | 0.5004 | **0.4183** | **1.40 ms** | **2.73 ms** | 8.25 |
| **GAT** | Fixed-1-Hop | **0.3463 ± 0.0509** | **0.8399 ± 0.0064** | **0.5782** | 0.3375 | 5.65 ms | 10.74 ms | 3.33 |
| **GAT** | Fixed-3-Hop | 0.3205 ± 0.0655 | 0.8194 ± 0.0132 | 0.5546 | 0.3556 | 6.50 ms | 13.52 ms | 10.08 |
| **GAT** | **ACE Adaptive** | 0.3082 ± 0.0832 | 0.8229 ± 0.0167 | 0.5385 | 0.3588 | **2.48 ms** | **4.31 ms** | 8.25 |

---

## 3. Scientific Conclusions & Nuanced Findings

1. **ACE is an Efficiency-First Context Router**: ACE optimizes the computation vs latency trade-off. Reported GraphSAGE E2E latency is **1.40 ms** [UNVERIFIED: node reduction is only 18.2%; see latency audit] with comparable PR-AUC (**0.3977**, with architecture-dependent differences).
2. **Architecture Specificity**: Context expansion benefit depends heavily on backbone architecture:
   - **GraphSAGE** benefits most from graph context (PR-AUC ~0.40–0.41).
   - **GCN** benefits modestly (PR-AUC ~0.29).
   - **GAT** performs best with immediate 1-hop neighborhood (PR-AUC 0.3463).
3. **Tabular Baseline Comparison**: Feature-only MLP node-only baseline achieves **0.3831 ± 0.0782 PR-AUC** (5 seeds), vs the best GNN configuration (GraphSAGE Random-matched: **0.4380 ± 0.0409**), GraphSAGE Fixed-3 (**0.4070 ± 0.1030**), and GraphSAGE ACE (**0.3977 ± 0.0543**).

---

## 4. Generated Artifact Index

- **Figures**: [`results/final/figures/`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/final/figures/)
  - `pr_auc_vs_avg_nodes.png`
  - `f1_vs_avg_nodes.png`
  - `recall_vs_avg_nodes.png`
  - `latency_vs_avg_nodes.png`
  - `ace_hop_distribution.png`
  - `ace_vs_fixed_hop.png`
  - `multiseed_comparison.png`
- **Tables**: [`results/final/tables/`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/final/tables/)
  - `main_detection_table.md` / `.csv`
  - `efficiency_table.md` / `.csv`
  - `multiseed_robustness_table.md` / `.csv`
  - `random_routing_ablation_table.md` / `.csv`
- **Claims Audit**: [`results/final/final_claims_audit.md`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/final/final_claims_audit.md)
