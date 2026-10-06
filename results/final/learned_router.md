# Learned Context Router Baseline: Failure Mode Diagnosis & Variant Evaluation

**Date**: 2026-10-06  
**Architecture**: GraphSAGE (5 random seeds: 42, 123, 456, 789, 2024)  
**Status**: Diagnosed & Completed  

---

## 1. Executive Summary

This report presents a thorough diagnostic audit and re-evaluation of the **Learned Context Router Baseline** (`src/analysis/train_learned_router.py`) on the Elliptic financial fraud dataset under the temporal causal protocol (Train: timestamps 1–34, Val: 35–40, Test: 41–49).

Key Diagnostic Conclusions:
1. **Routing Collapse Cause (Question 1)**: In Variant A (Original), 100% of test transactions were routed to 1-hop context because:
   - **Label Tie Bias**: 30.49% ($N=9,114$) of training transactions have exact cross-entropy (CE) loss ties across all 3 hops (mostly low-degree or isolated nodes where subgraphs are identical across depth). Deterministic tie-breaking ($h=1$) assigned label `1` to all tie cases, skewing training labels to a 59.02% majority for Hop 1 (59.02% Hop 1, 15.83% Hop 2, 25.16% Hop 3).
   - **Unweighted Logistic Regression**: Standard unweighted Multinomial Logistic Regression trained on raw uncalibrated probability thresholds predicts the majority class (Hop 1) for 100% of validation and test samples.
2. **Checkpoint Misalignment & PR-AUC Resolution (Question 2)**: The initial evaluation reported a PR-AUC of **0.4081** for 100% 1-hop routing vs **0.3800** for Fixed-1 because line 366 of `train_learned_router.py` loaded `sage_ace_seed{seed}.pt` (the **ACE dynamic model**) instead of `sage_fixed_1hop_seed{seed}.pt`. When evaluating 1-hop subgraphs with the correct `sage_fixed_1hop_seed{seed}.pt` checkpoint, Learned Router Variant A achieves **0.3800 ± 0.0638 PR-AUC**, reproducing Fixed-1 **EXACTLY**.
3. **Variant B Evaluation (Question 3)**: Filtering exact tie cases, applying `class_weight='balanced'`, and selecting hyperparameter $C=0.001$ based on validation router macro-F1 (0.2948) successfully recovers a multi-hop routing distribution: **36.8% Hop 1 (3,666 tx), 6.7% Hop 2 (673 tx), and 56.5% Hop 3 (5,634 tx)**.
4. **Downstream Efficacy (Question 4)**: Variant B achieves a downstream test PR-AUC of **0.3763 ± 0.0760** and F1 of **0.3755 ± 0.0442** with an average context size of **7.61 nodes** and **3.50 ms latency**. The performance difference between Variant A and Variant B is not statistically significant ($p = 0.5898$). Both router variants underperform ACE (**0.3977 ± 0.0841**) and Random-matched (**0.4380 ± 0.0779**).

---

## 2. Feature Statistics, Standardization & Tie Case Analysis (Question 1)

### 2.1 Causal Topological Features (Mean ± Std)
Four strictly causal topological features were computed for all 203,769 transactions across splits:

| Feature Name | Train Split (1–34, N=29,894) | Val Split (35–40, N=6,697) | Test Split (41–49, N=18,610) | Standardized? |
| :--- | :---: | :---: | :---: | :---: |
| `deg_1hop` (Temporal 1-hop degree) | 2.8625 ± 7.1380 | 3.0974 ± 8.2739 | 3.2975 ± 8.9635 | Yes (`StandardScaler`) |
| `density` (1-hop local density) | 0.0081 ± 0.0739 | 0.0059 ± 0.0595 | 0.0069 ± 0.0625 | Yes (`StandardScaler`) |
| `mean_nbr_deg` (Mean neighbor degree) | 16.1524 ± 43.9493 | 18.0310 ± 27.6125 | 19.9573 ± 28.2380 | Yes (`StandardScaler`) |
| `max_nbr_deg` (Max neighbor degree) | 24.6057 ± 67.0493 | 26.8323 ± 37.9002 | 30.1164 ± 37.6270 | Yes (`StandardScaler`) |

*Standardization Note*: `StandardScaler()` was fit exclusively on the Training split (`X_train`) and applied to `X_val` and `X_test`.

### 2.2 Training Set Tie & Zero-Neighbor Breakdown
- **Total Training Transactions**: 29,894
- **Zero 1-Hop Temporal Neighbors**: 0 (0.00% under temporal node filtering; static degree > 0)
- **Exact CE Loss Tie Across All 3 Hops** ($|L_1 - L_2| < 10^{-6}$ and $|L_2 - L_3| < 10^{-6}$): **9,114 transactions (30.49%)**
- **CE Loss Within 1% of Minimum Across All 3 Hops**: **8,343 transactions (27.91%)**

*Impact of Deterministic Tie-Breaking*: Assigning $h=1$ for all tie cases skews the training labels to:
- **Hop 1**: 17,643 transactions (**59.02%**)
- **Hop 2**: 4,731 transactions (**15.83%**)
- **Hop 3**: 7,520 transactions (**25.16%**)

### 2.3 Validation Diagnostics for Variant A
- **Mean Predicted Class Probabilities across Validation Set**:
  - $P(\text{Hop 1}) = 0.6011$, $P(\text{Hop 2}) = 0.1543$, $P(\text{Hop 3}) = 0.2447$
- **Validation Predicted Hop Distribution**: **100% Hop 1** (6,697 / 6,697)
- **Validation Confusion Matrix** (Rows = Ground Truth Hop, Columns = Predicted Hop):
  ```
  [[3407,    0,    0],
   [2201,    0,    0],
   [1089,    0,    0]]
  ```

---

## 3. GNN Checkpoint Audit & Fixed-1 Equivalence (Question 2)

### 3.1 Root Cause of 0.4081 vs 0.3800 PR-AUC Discrepancy
The initial learned router code loaded `sage_ace_seed{seed}.pt` (the **ACE dynamic-context GNN model**) during test time. Feeding 1-hop subgraphs into `sage_ace_seed{seed}.pt` yielded a mean PR-AUC of **0.4081**.

When loading the exact `sage_fixed_1hop_seed{seed}.pt` checkpoints corresponding to 1-hop predictions, a 100% 1-hop router reproduces Fixed-1 **EXACTLY** across all 5 seeds:

| Seed | Fixed-1 Checkpoint (`sage_fixed_1hop`) | ACE Checkpoint on 1-Hop Subgraphs (`sage_ace`) |
| :---: | :---: | :---: |
| **42** | 0.3652 | 0.4103 |
| **123** | 0.3958 | 0.4149 |
| **456** | 0.4559 | 0.3650 |
| **789** | 0.2808 | 0.4590 |
| **2024** | 0.4023 | 0.3915 |
| **Mean ± Std** | **0.3800 ± 0.0638** | **0.4081 ± 0.0357** |

---

## 4. Variant B Implementation & Validation Model Selection (Question 3)

### 4.1 Variant B Training Protocol
- **Tie Removal**: Filtered 9,114 exact tie transactions from training labels, retaining $N=20,780$ training transactions.
- **Class Balancing**: Applied `class_weight='balanced'` in Multinomial Logistic Regression.
- **Hyperparameter Selection**: Swept $C \in \{0.0001, 0.001, 0.01, 0.1, 1.0, 10.0, 100.0\}$ based on validation router **macro-F1 score** (not downstream GNN PR-AUC):
  - $C = 0.0001$: Val Macro-F1 = 0.2898
  - **$C = 0.0010$: Val Macro-F1 = 0.2948** (SELECTED)
  - $C = 0.0100$: Val Macro-F1 = 0.2911
  - $C = 0.1000$: Val Macro-F1 = 0.2925
  - $C = 1.0000$: Val Macro-F1 = 0.2920

### 4.2 Validation Diagnostics for Variant B ($C=0.001$)
- **Mean Predicted Class Probabilities across Validation Set**:
  - $P(\text{Hop 1}) = 0.3389$, $P(\text{Hop 2}) = 0.3344$, $P(\text{Hop 3}) = 0.3267$
- **Validation Predicted Hop Distribution**: Hop 1: 2,192 (32.7%), Hop 2: 535 (8.0%), Hop 3: 3,970 (59.3%)
- **Validation Confusion Matrix** (Variant B):
  ```
  [[1458,  319, 1630],
   [ 439,  120, 1642],
   [ 295,   96,  698]]
  ```

### 4.3 Test Routing Distribution per Seed (N=9,973 Test Transactions)
Because the router model is deterministic given input topological features $X_{\text{test}}$, the test routing distribution is identical across all 5 seeds:

| Variant | Hop 1 Count (%) | Hop 2 Count (%) | Hop 3 Count (%) | Avg Nodes | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Variant A** (Original) | 9,973 (100.0%) | 0 (0.0%) | 0 (0.0%) | 3.33 | 2.91 |
| **Variant B** (Balanced / No-Ties) | 3,666 (36.8%) | 673 (6.7%) | 5,634 (56.5%) | 7.61 | 3.50 |

---

## 5. Test Evaluation & Paired Significance Tests (Question 4)

### 5.1 Per-Seed Test Metrics (GraphSAGE, Corrected Checkpoints)

| Method | Seed | PR-AUC | ROC-AUC | F1 | Precision | Recall | Avg Nodes | Mean Latency (ms) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Variant A** | 42 | 0.3652 | 0.7276 | 0.3477 | 0.2882 | 0.4388 | 3.33 | 3.35 |
| **Variant A** | 123 | 0.3958 | 0.7303 | 0.4152 | 0.3548 | 0.5009 | 3.33 | 2.20 |
| **Variant A** | 456 | 0.4559 | 0.7600 | 0.4532 | 0.3807 | 0.5601 | 3.33 | 3.05 |
| **Variant A** | 789 | 0.2808 | 0.6946 | 0.3724 | 0.3116 | 0.4628 | 3.33 | 3.05 |
| **Variant A** | 2024 | 0.4023 | 0.7397 | 0.2887 | 0.2741 | 0.3049 | 3.33 | 2.88 |
| **Variant A Mean** | -- | **0.3800 ± 0.0638** | **0.7304** | **0.3754 ± 0.0631** | **0.3219** | **0.4535** | **3.33** | **2.91** |
| **Variant B** | 42 | 0.2494 | 0.6588 | 0.3298 | 0.2483 | 0.4907 | 7.61 | 3.55 |
| **Variant B** | 123 | 0.3761 | 0.7208 | 0.4141 | 0.3421 | 0.5268 | 7.61 | 2.99 |
| **Variant B** | 456 | 0.3871 | 0.7423 | 0.4094 | 0.3340 | 0.5286 | 7.61 | 3.62 |
| **Variant B** | 789 | 0.4212 | 0.7297 | 0.4014 | 0.3235 | 0.5300 | 7.61 | 3.92 |
| **Variant B** | 2024 | 0.4479 | 0.7460 | 0.3229 | 0.2764 | 0.3900 | 7.61 | 3.44 |
| **Variant B Mean** | -- | **0.3763 ± 0.0760** | **0.7195** | **0.3755 ± 0.0442** | **0.3049** | **0.4932** | **7.61** | **3.50** |

### 5.2 Paired Significance Tests (N=5 Seeds, df=4, Uncorrected)

| Comparison | Metric | Mean Arm 1 | Mean Arm 2 | Mean Delta | 95% CI of Delta | t-stat | p-value | Cohen's d_z | Significant? |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **ACE vs Learned-VarA** | `pr_auc` | 0.3977 | 0.3800 | +0.0177 | [-0.1110, +0.1464] | +0.381 | 0.7223 | +0.171 | No |
| **ACE vs Learned-VarB** | `pr_auc` | 0.3977 | 0.3763 | +0.0213 | [-0.0401, +0.0827] | +0.964 | 0.3898 | +0.431 | No |
| **Learned-VarA vs Random** | `pr_auc` | 0.3800 | 0.4380 | -0.0581 | [-0.1716, +0.0555] | -1.420 | 0.2287 | -0.635 | No |
| **Learned-VarB vs Random** | `pr_auc` | 0.3763 | 0.4380 | -0.0617 | [-0.1218, -0.0016] | -2.851 | 0.0464 | -1.275 | **Yes ($p<0.05$)** |
| **ACE vs Learned-VarA** | `f1` | 0.4183 | 0.3754 | +0.0429 | [-0.0340, +0.1198] | +1.549 | 0.1964 | +0.693 | No |
| **ACE vs Learned-VarB** | `f1` | 0.4183 | 0.3755 | +0.0428 | [-0.0094, +0.0951] | +2.277 | 0.0851 | +1.018 | No |
| **Learned-VarA vs Random** | `f1` | 0.3754 | 0.3956 | -0.0201 | [-0.0906, +0.0504] | -0.792 | 0.4729 | -0.354 | No |
| **Learned-VarB vs Random** | `f1` | 0.3755 | 0.3956 | -0.0201 | [-0.0756, +0.0355] | -1.002 | 0.3730 | -0.448 | No |

---

## 6. Plain Summary & Takeaways

1. **Failure Mode Resolved**: The apparent discrepancy where 100% 1-hop routing achieved 0.4081 PR-AUC was caused by an evaluation checkpoint bug (loading `sage_ace_seed{seed}.pt` instead of `sage_fixed_1hop_seed{seed}.pt`). Correcting the checkpoint loader reproduces Fixed-1 exactly (**0.3800 PR-AUC**).
2. **Routing Collapse Explanation**: Unweighted logistic regression collapsed to 100% 1-hop because 30.49% of training nodes are loss ties assigned to label 1, creating a 59.02% majority class.
3. **Variant B Behavior**: Class balancing and tie filtering produce a active multi-hop routing distribution (36.8% Hop 1, 6.7% Hop 2, 56.5% Hop 3) with **0.3763 PR-AUC** and **7.61 avg nodes**.
4. **Conclusion**: Simple 4-feature topological classifiers lack sufficient signal to predict optimal per-node GNN context depth accurately, causing learned routers to lag behind both ACE (0.3977) and Random-matched routing (0.4380).
