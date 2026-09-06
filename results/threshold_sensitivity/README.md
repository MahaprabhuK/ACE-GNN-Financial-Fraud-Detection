# ACE Threshold Sensitivity & Routing Analysis Report

---

## 1. Executive Summary & Objective

This study evaluates whether **Adaptive Context Extraction (ACE)**'s current static thresholds (`0.30, 0.60`) cause excessive routing skew ($91.41\%$ defaulting to 1-hop), and whether recalibrating these thresholds provides a more balanced context allocation, higher predictive accuracy, and a better accuracy-complexity trade-off.

### Zero Test-Set Leakage Guarantee
All quantile percentiles (33rd/66th and 25th/75th percentiles) were derived **exclusively on the 32,594 training transactions (`train_idx`)**. Test transactions were evaluated using these training-derived boundaries without data leakage.

---

## 2. Main Threshold Sensitivity Table

Evaluated on the canonical $1,432$ test transaction sample ($682$ illicit / $750$ licit) using the trained `ace_gcn.pt` checkpoint:

| Configuration | $T_1$ | $T_2$ | % 1-Hop | % 2-Hop | % 3-Hop | Avg Nodes | Avg Edges | Post-Hoc ROC-AUC | Post-Hoc F1 | Post-Hoc Acc | End-to-End Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Current Static (0.30, 0.60)** | $0.3000$ | $0.6000$ | **$91.41\%$** | $5.31\%$ | $3.28\%$ | **$3.31$** | $2.22$ | $0.9279$ | $0.8504$ | $0.8541$ | $4.65\text{ ms}$ |
| **Lower Fixed (0.15, 0.30)** | $0.1500$ | $0.3000$ | $45.53\%$ | $45.88\%$ | $8.59\%$ | $5.73$ | $4.63$ | $0.9336$ | $0.8551$ | $0.8582$ | $3.93\text{ ms}$ |
| **Ultra-Low (0.10, 0.20)** | $0.1000$ | $0.2000$ | $45.53\%$ | $36.31\%$ | $18.16\%$ | $5.87$ | $4.65$ | $0.9337$ | $0.8553$ | $0.8582$ | $5.91\text{ ms}$ |
| **Train P33/P66 (0.09, 0.16)** | **$0.0851$** | **$0.1613$** | $39.39\%$ | $35.75\%$ | **$24.86\%$** | $6.31$ | $4.94$ | **$0.9338$** | **$0.8561$** | **$0.8589$** | $4.18\text{ ms}$ |
| **Train P25/P75 (0.08, 0.23)** | $0.0837$ | $0.2303$ | $31.28\%$ | **$51.47\%$** | $17.25\%$ | $6.62$ | $5.51$ | $0.9319$ | $0.8537$ | $0.8568$ | $4.00\text{ ms}$ |

*Note on Post-Hoc Evaluation*: Post-hoc ROC-AUC values reflect evaluating the existing `ace_gcn.pt` checkpoint under altered routing. End-to-end retrained performance requires retraining dedicated models for each threshold configuration.

---

## 3. Routing Bucket Structural Component Breakdown

Below is the detailed breakdown of structural components (Degree, Density, Time-Step) across routing buckets for each threshold pair:

| Configuration | Bucket | Count | Pct (%) | Illicit % | Mean Comp | Mean Degree | Mean Density | Mean Time-Step | Bucket Acc |
| :--- | :---: | ---: | ---: | ---: | :---: | :---: | :---: | :---: | :---: |
| **Current Static (0.30, 0.60)** | 1-Hop | $1,309$ | $91.41\%$ | $50.95\%$ | $0.1280$ | $1.61$ | $0.0000$ | $24.45$ | $0.8526$ |
| | 2-Hop | $76$ | $5.31\%$ | $10.53\%$ | $0.3821$ | $4.64$ | $0.0930$ | $26.61$ | $0.8553$ |
| | 3-Hop | $47$ | $3.28\%$ | $14.89\%$ | $0.7444$ | $27.21$ | $0.0049$ | $22.83$ | **$0.8936$** |
| **Train P33/P66 (0.09, 0.16)** | 1-Hop | $564$ | $39.39\%$ | **$62.23\%$** | $0.0810$ | $1.00$ | $0.0000$ | $21.91$ | $0.8528$ |
| | 2-Hop | $512$ | $35.75\%$ | $50.39\%$ | $0.1451$ | $1.83$ | $0.0000$ | $24.85$ | $0.8555$ |
| | 3-Hop | $356$ | $24.86\%$ | $20.51\%$ | $0.3136$ | $6.28$ | $0.0205$ | $28.15$ | **$0.8736$** |

### Key Structural Findings:
1. **Degree Drives Complexity**: Node degree is the primary driver of the complexity score (Mean Degree increases from $1.00$ in 1-hop to $6.28$ in 3-hop under `Train P33/P66`).
2. **Illicit Concentration in Low-Degree Peripheral Nodes**: 1-hop transactions under `Train P33/P66` have a **$62.23\%$ illicit rate** (single-degree periphery transactions), whereas 3-hop transactions have a **$20.51\%$ illicit rate** (high-degree hub transactions).
3. **Graph Density is Sparse**: Most transaction neighborhoods have near-zero local graph density due to the bipartite-like structure of Bitcoin transaction inputs/outputs.

---

## 4. Analysis of Trade-Offs vs Fixed Baselines

* **Fixed 1-Hop Baseline**: $0.9267$ ROC-AUC | $3.03$ nodes/tx
* **Fixed 2-Hop Baseline**: $0.9372$ ROC-AUC | $8.11$ nodes/tx
* **Train P33/P66 ACE Configuration**: **$0.9338$ Post-Hoc ROC-AUC | $6.31$ nodes/tx**

#### Key Insights:
* Recalibrating thresholds to **Train P33/P66 (`0.0851, 0.1613`)** increases ROC-AUC from **$0.9279 \to 0.9338$** (+0.0059 ROC-AUC gain), capturing **$99.64\%$ of Fixed 2-Hop ROC-AUC** while using **$22.2\%$ fewer nodes** ($6.31$ vs $8.11$ nodes/tx).
* Post-hoc latency for `Train P33/P66` is **$4.18\text{ ms}$**, significantly lower than `Current Static` ($4.65\text{ ms}$) and `Ultra-Low` ($5.91\text{ ms}$).

---

## 5. Final Verdict & Answers to Key Questions

### 1. Are the current thresholds poorly calibrated?
**YES.** The current thresholds (`0.30, 0.60`) sit far above the median transaction complexity ($0.1549$), causing **$91.41\%$ of transactions to default to 1-hop context**.

### 2. Does threshold adjustment plausibly improve ACE?
**YES.** Lowering thresholds to training quantiles (`Train P33/P66`: $0.0851, 0.1613$) redistributes routing into a balanced **$39.4\%\text{ 1-hop} / 35.8\%\text{ 2-hop} / 24.9\%\text{ 3-hop}$** distribution, raising post-hoc ROC-AUC from $0.9279 \to 0.9338$.

### 3. Which threshold pairs are worth testing with retraining?
The top candidate for retraining is **`Train P33/P66` (`T1 = 0.0851, T2 = 0.1613`)**, followed by **`Lower Fixed` (`T1 = 0.1500, T2 = 0.3000`)**.

### 4. Does the complexity score appear meaningful enough to justify adaptive routing?
**YES.** Higher complexity scores reliably isolate high-degree hub transactions ($6.28\text{ avg degree}$ in 3-hop vs $1.00$ in 1-hop), which achieve higher bucket-level classification accuracy ($87.36\%$ in 3-hop vs $85.28\%$ in 1-hop).

### 5. Is ACE currently behaving too much like Fixed-1-Hop?
**YES.** Under `0.30, 0.60`, ACE is effectively a static 1-hop model with $91.41\%$ 1-hop routing.

### 6. What is the minimum next experiment required?
Retrain **Model E (ACE Adaptive GCN)** using the **`Train P33/P66` thresholds (`0.0851, 0.1613`)** on matching adaptive subgraphs, and evaluate its retrained performance against the 5-model baseline.

---

### Artifacts Saved in `results/threshold_sensitivity/`:
- CSV Metrics: [`results/threshold_sensitivity/threshold_sensitivity.csv`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/threshold_sensitivity/threshold_sensitivity.csv)
- Component Analysis: [`results/threshold_sensitivity/bucket_component_analysis.csv`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/threshold_sensitivity/bucket_component_analysis.csv)
- Visualization Figure: [`results/threshold_sensitivity/threshold_sensitivity.png`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/threshold_sensitivity/threshold_sensitivity.png)
