# Final Validation Audit & Claim Audit Report

---

## 1. Latency Validation Analysis

A detailed inspection of the timing methodology in [`src/evaluation/train_context_models.py`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/train_context_models.py) and [`src/evaluation/train_recalibrated_ace.py`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/train_recalibrated_ace.py) reveals:

### Experimental Control Audit:
* **Identical Test Set**: **YES** ($1,432$ test transactions, $682$ illicit / $750$ licit).
* **Identical Hardware**: **YES** (NVIDIA GeForce RTX 3050 6GB Laptop GPU).
* **CUDA Synchronization**: **YES** (`torch.cuda.synchronize()` before and after every timing block).
* **Components Timed for Subgraph Models**:
  * $\text{Latency}_{\text{ctx}}$: NetworkX graph traversal / neighborhood extraction time.
  * $\text{Latency}_{\text{gcn}}$: PyG `Data` tensor conversion + GPU forward pass time (`eval_model(pyg_data.x, pyg_data.edge_index)`).
  * $\text{Latency}_{\text{e2e}}$: $\text{Latency}_{\text{ctx}} + \text{Latency}_{\text{gcn}}$.

### Critical Methodological Caveat on Full-Graph Latency:
* **Full-Graph GCN ($0.1565\text{ ms/tx}$)**: Measured by executing **a single parallel GPU forward pass** over all $203,769$ nodes simultaneously ($0.224\text{ s}$ total GPU execution time) and dividing by $1,432$.
* **Subgraph Models (Fixed 1/2/3-Hop & ACE)**: Measured by executing **1,432 individual per-transaction Python iterations**, involving separate NetworkX extractions, PyG tensor instantiations, and CUDA kernel launch overheads per transaction.

> **Verdict on Latency Comparability**: Subgraph model latencies (Fixed 1-Hop: $5.02\text{ ms}$, Fixed 2-Hop: $3.54\text{ ms}$, Fixed 3-Hop: $3.87\text{ ms}$, Recalibrated ACE: $2.09\text{ ms}$) are **100% directly comparable with each other** because they used identical per-transaction loop structures. However, comparing per-transaction subgraph latency against batched Full-Graph latency ($0.16\text{ ms}$) is comparing unbatched individual lookups against batched parallel execution.

---

## 2. Unrounded Metric Validation from CSV Files

Extracted directly from `results/context_training_ablation/training_ablation_metrics.csv` and `results/threshold_sensitivity/retrained_ace_metrics.csv`:

| Model | ROC-AUC | PR-AUC | F1 | Precision | Recall | Avg Nodes | Avg Edges | End-to-End Latency |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Full-Graph GCN** | $0.960673$ | $0.961083$ | $0.896247$ | $0.899557$ | $0.892962$ | $203,769.0000$ | $234,355.0000$ | $0.1565\text{ ms}$ |
| **Fixed-1-Hop GCN** | $0.926747$ | $0.914088$ | $0.847328$ | $0.797862$ | $0.903226$ | $3.031425$ | $2.069832$ | $5.0245\text{ ms}$ |
| **Fixed-2-Hop GCN** | $0.937241$ | $0.931024$ | $0.854659$ | $0.839041$ | $0.870968$ | $8.111732$ | $7.383380$ | $3.5382\text{ ms}$ |
| **Fixed-3-Hop GCN** | $0.936514$ | $0.923015$ | $0.857739$ | $0.814211$ | $0.906158$ | $9.869413$ | $7.888268$ | $3.8680\text{ ms}$ |
| **Original ACE ($0.30, 0.60$)** | $0.927935$ | $0.915242$ | $0.850412$ | $0.830800$ | $0.870968$ | $3.305168$ | $2.215782$ | $3.9373\text{ ms}$ |
| **Recalibrated ACE ($0.0851, 0.1613$)** | **$0.937128$** | **$0.927591$** | **$0.848348$** | **$0.869231$** | **$0.828446$** | **$6.311452$** | **$4.937151$** | **$2.0904\text{ ms}$** |

---

## 3. Precise Arithmetic Calculations: Recalibrated ACE vs. Fixed 2-Hop

Using exact unrounded values:

* **ROC-AUC Difference**: 
  $$\text{ACE } (0.937128) - \text{Fixed 2-Hop } (0.937241) = \mathbf{-0.000113} \quad (-0.012\%)$$
  *Recalibrated ACE effectively matches Fixed 2-Hop ROC-AUC ($0.9371$ vs $0.9372$).*

* **Node Volume Reduction**:
  $$\frac{8.111732 - 6.311452}{8.111732} = \frac{1.800280}{8.111732} = \mathbf{22.193\%} \approx \mathbf{22.2\%}$$

* **Edge Volume Reduction**:
  $$\frac{7.383380 - 4.937151}{7.383380} = \frac{2.446229}{7.383380} = \mathbf{33.131\%} \approx \mathbf{33.1\%}$$

* **End-to-End Per-Transaction Latency Reduction**:
  $$\frac{3.538200 - 2.090400}{3.538200} = \frac{1.447800}{3.538200} = \mathbf{40.919\%} \approx \mathbf{40.9\%}$$

---

## 4. Threshold & Data Verification Audit

1. **Training-Set Derivation**: Verified. $T_1 = 0.0851$ (33.33rd percentile) and $T_2 = 0.1613$ (66.67th percentile) were computed strictly on `train_idx` (32,594 training transactions).
2. **Model Training Integrity**: Verified. `train_recalibrated_ace.py` extracted training subgraphs using $T_1 = 0.0851, T_2 = 0.1613$, trained 100 epochs, and saved checkpoint `results/threshold_sensitivity/ace_gnn_p33_p66.pt`.
3. **Test Sample Consistency**: Verified. All 6 models were evaluated on the identical 1,432 test transactions ($682$ illicit / $750$ licit).

---

## 5. Systematic Claim Audit (10 Core Statements)

| # | Statement | Status | Precise Justification / Correct Wording |
|---|:---|:---:|:---|
| 1 | *"ACE achieves comparable ROC-AUC to Fixed-2-Hop."* | **SUPPORTED** | Recalibrated ACE achieves $0.9371$ ROC-AUC vs $0.9372$ for Fixed 2-Hop (difference of $-0.0001$). |
| 2 | *"ACE uses 22.2% fewer nodes than Fixed-2-Hop."* | **SUPPORTED** | Exact node reduction is $\frac{8.1117 - 6.3115}{8.1117} = 22.19\% \approx 22.2\%$. |
| 3 | *"ACE uses 33.2% fewer edges than Fixed-2-Hop."* | **PARTIALLY SUPPORTED** | Exact edge reduction is $\mathbf{33.1\%}$ ($\frac{7.3834 - 4.9372}{7.3834} = 33.13\%$). <br>**Correct Wording**: *"ACE uses 33.1% fewer edges than Fixed-2-Hop."* |
| 4 | *"ACE is 40.9% faster than Fixed-2-Hop."* | **SUPPORTED** | For per-transaction unbatched inference, latency drops from $3.54\text{ ms} \to 2.09\text{ ms}$ ($\frac{3.5382 - 2.0904}{3.5382} = 40.92\%$). |
| 5 | *"ACE improves over Fixed-1-Hop."* | **SUPPORTED** | Recalibrated ACE outperforms Fixed 1-Hop in ROC-AUC ($0.9371$ vs $0.9267$), PR-AUC ($0.9276$ vs $0.9141$), Precision ($0.8692$ vs $0.7979$), and Latency ($2.09\text{ ms}$ vs $5.02\text{ ms}$). |
| 6 | *"Threshold recalibration improves ACE."* | **SUPPORTED** | Retraining ACE under training quantiles increased ROC-AUC from $0.9279 \to 0.9371$ (+0.0092 gain) and reduced latency from $3.94\text{ ms} \to 2.09\text{ ms}$. |
| 7 | *"ACE provides an accuracy-context-efficiency trade-off."* | **SUPPORTED** | ACE delivers Fixed 2-Hop ROC-AUC while reducing graph processing volume by $22.2\%$ and per-transaction latency by $40.9\%$. |
| 8 | *"ACE is faster than Full-Graph GCN."* | **NOT SUPPORTED** | Full-Graph GCN evaluates all nodes in a single parallel GPU batch pass ($0.16\text{ ms/tx}$), whereas per-transaction ACE subgraph extraction takes $2.09\text{ ms/tx}$. <br>**Correct Wording**: *"ACE drastically reduces memory context size relative to Full-Graph GCN, though Full-Graph GCN remains faster when evaluating the entire graph in a single GPU batch."* |
| 9 | *"ACE reduces memory usage."* | **SUPPORTED** | ACE reduces per-transaction graph tensor sizes from $203,769$ nodes (Full Graph) or $8.11$ nodes (Fixed 2-Hop) down to $6.31$ nodes. |
| 10 | *"ACE is more accurate than Fixed-3-Hop."* | **PARTIALLY SUPPORTED** | ACE has higher ROC-AUC ($0.9371$ vs $0.9365$) and Precision ($0.8692$ vs $0.8142$), but lower F1 ($0.8483$ vs $0.8577$) and Recall ($0.8284$ vs $0.9062$). <br>**Correct Wording**: *"ACE achieves higher ROC-AUC and Precision than Fixed-3-Hop while using 36.0% fewer nodes, though Fixed-3-Hop retains higher Recall."* |

---

### Artifact Created:
* Audit Document: [`results/threshold_sensitivity/final_claim_audit.md`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/results/threshold_sensitivity/final_claim_audit.md)
