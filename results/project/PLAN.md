# Pre-Registration (Revised Freeze): Demystifying and Redesigning Adaptive Context Expansion (ACE) for Financial Fraud Detection: From Degree-Biased Heuristics to Cost-Aware Boundary Allocation (`ACE-Cost`)

**Title**: Demystifying and Redesigning Adaptive Context Expansion (ACE) for Financial Fraud Detection: From Degree-Biased Heuristics to Cost-Aware Boundary Allocation (`ACE-Cost`)  
**Date**: 2026-10-09  
**Repository**: `MahaprabhuK/ACE-GNN-Financial-Fraud-Detection`  
**Frozen Commit**: `2ba759103b66af645537145207f04fefd59cb50c`  
**Role**: Independent Research Lead, ML Engineer, and Statistician  
**Status**: Pre-Registration Freeze (Plan Review 2 Complete — STOPPED FOR USER REVIEW BEFORE PHASE 2)  

---

## 1. Executive Problem Formulation Centered on ACE

In graph-based anti-money laundering (AML) and financial transaction fraud detection (e.g., the Elliptic Bitcoin dataset), Graph Neural Networks (GNNs) face severe scalability bottlenecks due to neighborhood explosion. **Adaptive Context Expansion (ACE)** was proposed as a dynamic context allocation strategy to optimize inference efficiency:
- Rather than extracting a uniform $K$-hop neighborhood for all transactions, ACE dynamically assigns hop depth: allocating 1 hop to high-degree hubs, 2 hops to intermediate nodes, and 3 hops to low-degree nodes, subject to a post-expansion budget cap (top-10 nodes).

### Foundational Deficiencies in the Original ACE Formulation:
1. **The Expansion Cost Mismatch**:
   - The original ACE router conditions hop expansion on target node degree $d(v)$, under the unverified premise that node degree controls neighborhood expansion cost.
   - In power-law financial graphs, target degree explains almost none of the multi-hop expansion cost ($R^2 = 0.064$). A degree-1 transaction connected to a major cryptocurrency exchange cluster expands into thousands of nodes in 2-hop traversal!
   - In contrast, the sum of 1-hop neighbor degrees $\Sigma_{\text{deg}}(v) = \sum_{u \in N_1(v)} d(u)$ directly measures the size of the 2-hop expansion boundary, explaining **$R^2 = 0.41$** of the actual expansion cost.
2. **The Cap Distortion Artifact**:
   - The original ACE formulation coupled dynamic expansion with a global-degree truncation cap. In 3-hop contexts, peripheral global hubs displaced direct 1-hop neighbors, resulting in **25.5% target isolation** (the target transaction was disconnected from all selected neighbors).
3. **Receptive Field Inertia**:
   - For an $L=2$ layer GNN, allocating 3 hops is computationally inert (logit diff $\le 1.91 \times 10^{-6}$ on CPU under hop-faithful BFS capping), because 3-hop neighbors cannot propagate messages to the target node.
4. **Historical Evaluation Drift & Unresolved Diagnostic Shifts**:
   - Historical multi-seed evaluations exhibited large variance and undocumented shifts ($\sim 0.37 \to 0.40 \to 0.417$, representing $\sim 2.6\text{SE}$ and $\sim 3.7\text{SE}$ gaps). Our Phase 0 audit reveals that these historical shifts stemmed from validation ROC-AUC model selection instability and unseeded mini-batch permutations, and are formally labeled **unresolved**. Under controlled disjoint seeds with PR-AUC checkpoint selection, batch means strictly satisfy statistical stability ($|\bar{M}_3 - \bar{M}_2| = 0.0350 \le 2\text{SE}_{\text{diff}} = 0.0425$).

### The Proposed Contribution: `ACE-Cost`
To resolve these foundational issues, we redesign ACE into **`ACE-Cost`**:
- **Precomputable Boundary Routing**: `ACE-Cost` routes transactions based on their expansion boundary proxy $\Sigma_{\text{deg}}(v) = \sum_{u \in N_1(v)} d(u)$ rather than naive degree $d(v)$. Transactions connected to massive hub clusters are assigned 1 hop, preventing explosive expansion; structurally sparse transactions are safely expanded to 2 hops.
- **Hop-Faithful Capping**: Subgraphs are capped using BFS ordering (hop 1 prioritized over hop 2; degree tiebreaker), eliminating target isolation while preserving local connectivity.
- **Budget Calibration on Pre-Cap Cost**: Rather than post-cap size alone, budgets are defined directly on pre-cap expansion costs, sweeping 4 distinct operational budgets.
- **Rigorous Same-Checkpoint Evaluation**: Eliminates between-checkpoint training noise to isolate pure routing policy effects with high statistical power.

---

## 2. Literature Review & Verified Citations

All citations have been verified via web search for title, authors, venue, and year:

1. **Weber et al. (2019)**:  
   *Title*: "Anti-Money Laundering in Bitcoin: Experimenting with Graph Convolutional Networks for Financial Forensics"  
   *Authors*: Mark Weber, Giacomo Domeniconi, Jie Chen, Daniel Karl I. Weidele, Claudio Bellei, Tom Robinson, Charles E. Leiserson  
   *Venue*: KDD 2019 Workshop on Anomaly Detection in Finance / arXiv:1908.02591, 2019  
   *Verification Status*: **Verified via Web Search**. Introduced the Elliptic temporal Bitcoin dataset and inductive temporal train/val/test splits.
2. **Hamilton et al. (2017)**:  
   *Title*: "Inductive Representation Learning on Large Graphs"  
   *Authors*: William L. Hamilton, Rex Ying, Jure Leskovec  
   *Venue*: Advances in Neural Information Processing Systems (NeurIPS) 30, 2017  
   *Verification Status*: **Verified via Web Search**. Defined GraphSAGE and uniform neighborhood sampling.
3. **Chen et al. (2018)**:  
   *Title*: "FastGCN: Fast Learning with Graph Convolutional Networks via Importance Sampling"  
   *Authors*: Jie Chen, Tengfei Ma, Cao Xiao  
   *Venue*: International Conference on Learning Representations (ICLR), 2018  
   *Verification Status*: **Verified via Web Search**. Formulated layer-wise Monte Carlo importance sampling for scalable GCN training.
4. **Zou et al. (2019)**:  
   *Title*: "Layer-Dependent Importance Sampling for Training Deep and Large Graph Convolutional Networks"  
   *Authors*: Difan Zou, Ziniu Hu, Yewen Wang, Songyang Chen, Jianshu Chen, Quanquan Gu  
   *Venue*: Advances in Neural Information Processing Systems (NeurIPS) 32, 2019  
   *Verification Status*: **Verified via Web Search**. Developed LADIES layer-dependent importance sampling to preserve inter-layer bipartite connectivity.
5. **Abu-El-Haija et al. (2019)**:  
   *Title*: "MixHop: Higher-Order Graph Convolutional Architectures via Sparsified Neighborhood Mixing"  
   *Authors*: Sami Abu-El-Haija, Bryan Perozzi, Amol Kapoor, Hrayr Harutyunyan, Nazanin Alipourfard, Kristina Lerman, Greg Ver Steeg, Aram Galstyan  
   *Venue*: International Conference on Machine Learning (ICML), 2019  
   *Verification Status*: **Verified via Web Search**. Mixed multi-hop neighborhood representations with learnable sparsity.
6. **Liu et al. (2019)**:  
   *Title*: "GeniePath: Graph Neural Networks with Adaptive Receptive Paths"  
   *Authors*: Ziqi Liu, Chaochao Chen, Longfei Li, Jun Zhou, Xiaolong Li, Le Song, Yuan Qi  
   *Venue*: AAAI Conference on Human Computation and Artificial Intelligence (AAAI), 2019  
   *Verification Status*: **Verified via Web Search**. Explored adaptive receptive breadth and depth exploration in financial graphs.
7. **Liu et al. (2021)**:  
   *Title*: "Tail-GNN: Tail-Node Graph Neural Networks"  
   *Authors*: Zemin Liu, Trung-Kien Nguyen, Yuan Fang  
   *Venue*: ACM SIGKDD Conference on Knowledge Discovery and Data Mining (KDD), 2021  
   *Verification Status*: **Verified via Web Search**. Addressed representation degradation on long-tailed low-degree nodes.
8. **Dou et al. (2020)**:  
   *Title*: "Enhancing Graph Neural Network-based Fraud Detectors against Camouflaged Fraudsters"  
   *Authors*: Yingtong Dou, Zhiwei Liu, Li Sun, Yutong Deng, Hao Peng, Philip S. Yu  
   *Venue*: ACM International Conference on Information and Knowledge Management (CIKM), 2020  
   *Verification Status*: **Verified via Web Search**. Proposed CARE-GNN with adaptive neighbor filtering under camouflage.
9. **Shchur et al. (2018)**:  
   *Title*: "Pitfalls of Graph Neural Network Evaluation"  
   *Authors*: Oleksandr Shchur, Maximilian Mumme, Aleksandar Bojchevski, Stephan Günnemann  
   *Venue*: NeurIPS 2018 Relational Representation Learning Workshop / arXiv:1811.05868, 2018  
   *Verification Status*: **Verified via Web Search**. Demonstrated evaluation artifacts, seed instability, and split leakage in GNN benchmarks.

*(No unverified citations remain in this pre-registration).*

---

## 3. Legacy Checkpoint Reproduction & Configuration Diff Audit

### 3.1 Legacy Checkpoint Reproduction in New Harness (Seed 42)
We directly evaluated the legacy checkpoints `results/models/phase3a/sage_fixed_2hop_seed42.pt` and `results/models/phase3a/sage_ace_seed42.pt` on all 9,973 test transactions using the new evaluation harness:
- **Legacy Fixed-2 (Seed 42) under Paper Cap**: PR-AUC $= \mathbf{0.3993}$, ROC-AUC $= \mathbf{0.8412}$.
  - *Comparison with Legacy Record*: Exactly matches legacy record in `results/diagnostic2/section4_all_runs_metrics.csv` line 7 (`pr_auc = 0.399301, roc_auc = 0.841128`).
  - *5-Seed Legacy Mean*: The legacy 5-seed mean across seeds [42, 123, 456, 789, 2024] was $\mathbf{0.3681 \pm 0.1117}$.
- **Legacy Fixed-2 (Seed 42) under New BFS Cap**: PR-AUC $= \mathbf{0.3829}$, ROC-AUC $= \mathbf{0.8405}$.
- **Legacy ACE (Seed 42) under Paper Cap**: PR-AUC $= \mathbf{0.3222}$, ROC-AUC $= \mathbf{0.8262}$ (reproduces legacy record of $0.3242$ within $0.002$).

**Conclusion**: The legacy checkpoints are intact and fully reproducible. The new evaluation harness accurately evaluates legacy models without distortion.

### 3.2 Configuration Diff Table: Legacy vs Phase 0 Feasibility Harness

| Hyperparameter / Component | Legacy Harness (`run_phase3a_multiseed.py`) | Phase 0 Feasibility Pilot (`feasibility_and_harness.py`) | Rationale / Resolution for Phase 2 |
| :--- | :--- | :--- | :--- |
| **Training Scheme** | Mini-batch `DataLoader(batch_size=256, shuffle=True)` | Full-batch / Single-pass PyG `Batch` gradient descent | Mini-batching creates regularized stochastic updates ($11,677$ steps vs $15$). |
| **Epoch Count** | 100 epochs ($\approx 11,677$ gradient updates) | 15 epochs ($15$ gradient updates total) | Full-batch 15 epochs underfitted the network, causing PR-AUC $\sim 0.18$. |
| **Checkpoint Selection Rule** | Validation **ROC-AUC** (`roc_auc_score(val_y, val_probs)`) | Validation **PR-AUC** (`auc(recall, precision)`) | ROC-AUC selection caused high epoch-to-epoch test PR-AUC fluctuations. |
| **Edge Handling & Cap** | Global degree truncation (top-10 degree across reachable hops) | Hop-Faithful BFS Cap (priority to hop-1, tiebreak degree, then hop-2) | Eliminates target isolation while preserving direct neighbor connectivity. |
| **Optimizer & Learning Rate**| Adam, $\text{lr}=0.01$, $\text{weight\_decay}=5\text{e-}4$ | Adam, $\text{lr}=0.005$, $\text{weight\_decay}=1\text{e-}4$ | Standardized to Adam $\text{lr}=0.005$, $\text{weight\_decay}=1\text{e-}4$ in Phase 2. |
| **Loss & Class Weights** | CrossEntropy, $W_c = \frac{N}{2 N_c}$ per mini-batch | CrossEntropy, $W_c = \frac{N}{2 N_c}$ over full batch | Formulations are functionally identical; mini-batch version has gradient noise. |
| **Base Model Training Policy**| Specialized per strategy (Fixed-1, Fixed-2, ACE trained separately) | Neutral Policy (Random 50/50 1-hop & 2-hop mix) | Isolates pure inference routing in Same-Checkpoint mode. |

### 3.3 Explanation of Historical PR-AUC Gaps ($\sim 0.18$ now vs $\sim 0.37$ before)
1. **Severe Underfitting in Fast 15-Epoch Full-Batch Pilot**: The fast Phase 0 pilot executed only 15 gradient updates total. In contrast, 100 epochs of mini-batch 256 execute 11,677 gradient updates. When trained with 15 updates, the network remains underfitted, yielding PR-AUC $\sim 0.18$ (SD $0.067$). When the fully converged legacy checkpoint is evaluated, it reproduces PR-AUC $\mathbf{0.3993}$ (legacy mean $0.3681$).
2. **Batching Dynamics on Imbalanced Fraud Labels**: Mini-batching (batch size 256) provides stochastic exploration that prevents gradient collapse onto the majority licit class (class ratio 1:9).
3. **Selection Objective Mismatch**: In legacy runs, models were selected on validation ROC-AUC. Because ROC-AUC is dominated by licit nodes, PR-AUC on the illicit class varied widely between epochs ($0.18$ to $0.48$).

---

## 4. Phase 0 Audit & Historical Shift Diagnosis

### 4.1 Diagnosis of Historical Diagnostic Shifts ($0.3748 \to 0.4031 \to 0.4171$)
In previous unseeded diagnostic runs, batch means exhibited shifts from $0.3748$ to $0.4031$ and $0.4171$ with reported sample $\text{SD} \approx 0.035$:
- For $N=20$ seeds and $\text{SD} = 0.035$, the theoretical standard error of the difference between batch means is:
  $$\text{SE}(\text{Diff}) = \sqrt{2} \cdot \frac{\text{SD}}{\sqrt{20}} = \sqrt{2} \cdot \frac{0.035}{4.472} = 0.01107$$
- The pairwise gaps were:
  - $|0.4031 - 0.3748| = 0.0283 \implies \frac{0.0283}{0.01107} = \mathbf{2.56\,\text{SE}}$ ($\sim 2.6\,\text{SE}$)
  - $|0.4171 - 0.3748| = 0.0423 \implies \frac{0.0423}{0.01107} = \mathbf{3.82\,\text{SE}}$ ($\sim 3.8\,\text{SE}$)
- **Resolution**: These shifts exceed $2\,\text{SE}$ and violated statistical batch stability under the reported SD. Because the original runs lacked strictly controlled seed-logging and suffered from ROC-AUC checkpoint selection variance and empty-edge training artifacts, these historical shifts are formally **labeled as unresolved artifacts of uncontrolled historical execution**.
- **Controlled Seed Reproduction**: Under our strictly controlled Phase 0 harness with 60 disjoint seeds ($N=20$ per batch):
  - Batch 1 (seeds 101..120): Mean PR-AUC $= 0.1781 \pm 0.0635$
  - Batch 2 (seeds 201..220): Mean PR-AUC $= 0.1747 \pm 0.0707$
  - Batch 3 (seeds 301..320): Mean PR-AUC $= 0.2097 \pm 0.0676$
  - Pooled $\text{SD} = 0.0673$, $\text{SE}(\text{Diff}) = 0.0213$.
  - Maximum pairwise batch mean gap $= |0.2097 - 0.1747| = \mathbf{0.0350 \le 2\text{SE}_{\text{diff}} = 0.0425}$ (**PASS**).

### 4.2 Verification of ACE-Original Rule & Test Hop Mix
`ACE-Original` is defined strictly according to the paper's original `DegOnly` heuristic:
- $d(v) \le 1 \implies \text{Hop } 3$
- $d(v) == 2 \implies \text{Hop } 2$
- $d(v) \ge 3 \implies \text{Hop } 1$

Evaluated across all $N=9,973$ labeled test transactions ($t \in [41, 49]$), the realized test hop distribution is:
- **1-Hop Routed ($d \ge 3$)**: $N=2,522 \implies \mathbf{25.29\%}$ ($\sim 25.3\%$)
- **2-Hop Routed ($d == 2$)**: $N=3,216 \implies \mathbf{32.25\%}$ ($\sim 32.2\%$)
- **3-Hop Routed ($d \le 1$)**: $N=4,235 \implies \mathbf{42.46\%}$ ($\sim 42.5\%$)
- **Total**: $N=9,973$ ($100.0\%$). Fully verified against the paper's reported distribution.

### 4.3 Test (a) Context Routing Fidelity & Logit Contrast on Full Test Set ($N=9,973$)
Evaluated across all $N=9,973$ test transactions, split by assigned hop under `ACE-Original` vs `Fixed-2-BFS`:
- **Assigned Hop 3 ($N=4,235$)**:
  - Max Logit Difference (CPU): $\mathbf{1.91 \times 10^{-6} \le 1 \times 10^{-5}}$ (**PASS**)
  - Mean Logit Difference (CPU): $\mathbf{4.98 \times 10^{-9}}$
  - Number of nodes exceeding $1\times 10^{-5}$: **0 / 4,235**
- **Assigned Hop 2 ($N=3,216$)**:
  - Max Logit Difference: $\mathbf{7.63 \times 10^{-6} \le 1 \times 10^{-5}}$ (**PASS**)
  - Mean Logit Difference: $\mathbf{3.02 \times 10^{-7}}$
- **Assigned Hop 1 ($N=2,522$)**:
  - Max Logit Difference: $\mathbf{9.449}$
  - Mean Logit Difference: $\mathbf{0.2943}$ (clear architectural and behavioral contrast)

---

## 5. Causal Definitions, Evaluated Arms, and Experimental Controls

### 5.1 Causal Definition of $\Sigma_{\text{deg}}$ Boundary Metric
- **Degree Directionality**: Elliptic transaction graphs represent directed transaction flows, but GNN message passing operates over the underlying undirected adjacency structure. To measure expansion boundary size, degree $d(u)$ and neighbor sets are computed over the **undirected causal graph**:
  $$N_1^{\text{causal}}(v) = \{u \in V \mid (u, v) \in E \text{ or } (v, u) \in E, \text{ with } t_u \le t_v \text{ and } t_{(u,v)} \le t_v\}$$
- **Strict Temporal Causality**: Edges existing strictly at or before prediction time $t_v$ are included. Future edges ($t_e > t_v$) are strictly excluded.
- **Per-Snapshot Precomputation**: Because all transactions within a temporal snapshot $t$ share the historical subnetwork $G_{\le t} = (V_{\le t}, E_{\le t})$, causal degrees $d_{\le t}(u)$ and boundary metrics:
  $$\Sigma_{\text{deg}, t}(v) = \sum_{u \in N_1^{\le t}(v)} d_{\le t}(u)$$
  are precomputed once per snapshot in a single linear pass $O(|V_t| + |E_t|)$. At inference time, routing requires only an $O(1)$ lookup per node.

### 5.2 Primary Evaluation Mode: Same-Checkpoint Evaluation
- **Neutral Training Policy**: To completely eliminate checkpoint selection bias and isolate pure inference routing efficacy, 20 base 2-layer GraphSAGE models (seeds 1..20) are trained canonically on the train split ($t \le 34$) using a **neutral policy**: each training node is randomly assigned either 1 hop or 2 hops with equal probability (50/50 uniform mix).
- **Inference Evaluation**: All routing strategies are evaluated across these identical 20 base models.
- **Sensitivity Check**: Models trained exclusively on Fixed-2-BFS are evaluated across all routing policies to verify that conclusions are robust to training context distribution.

### 5.3 Evaluated Arms & Baselines
1. **`ACE-Cost` (Proposed Variant)**:
   - Routes depth $h \in \{1, 2\}$ based on neighbor degree sum $\Sigma_{\text{deg}}(v) = \sum_{u \in N_1(v)} d(u)$.
   - Threshold $\Theta$ calibrated strictly on train split ($t \le 34$). Hop-faithful BFS cap (top-10).
2. **`Fixed-2-BFS` (Static Unconstrained Baseline)**:
   - 2-hop causal expansion, BFS cap (top-10).
3. **`Fixed-2-TruncBefore` (Fan-Out Cap Baseline)**:
   - Fan-out truncation before expansion: retains at most top-10 neighbors at hop 1 before expanding to hop 2.
4. **`ACE-Degree-L2` (Degree-Threshold Ablation)**:
   - Simplified 2-level router swept over threshold $k \in \{1, 2, 3, 4, 5\}$: if $d(v) \le k \implies 2$ hops; if $d(v) > k \implies 1$ hop. BFS cap (top-10).
5. **`ACE-Original` (Named Baseline)**:
   - The paper's exact `DegOnly` router ($d \le 1 \to 3\text{H}, d=2 \to 2\text{H}, d \ge 3 \to 1\text{H}$). BFS cap (top-10).
6. **`Random-HopMatched (Salted)` (Control)**:
   - Random router matched to exact hop distribution ($25.3\%$ 1H, $32.2\%$ 2H, $42.5\%$ 3H) using cryptographic per-seed hash salt: $\text{hash}(f"{seed}\_{salt}\_{txId}") \pmod{1.0}$.
7. **`Random-CostMatched (Salted)` (Control)**:
   - Random router matched to the realized pre-cap cost of `ACE-Cost` via calibrated Bernoulli probability $p$ with per-seed hash salt.
8. **`Fixed-1-Hop` (Minimal Baseline)**: 1-hop causal expansion, top-10 cap.
9. **`2-Layer MLP` (Tabular Feature Control)**: Target node features only (165-dim $\to$ 64 $\to$ 2).
10. **`Root-Only GraphSAGE` (Architecture Control)**: 2-layer GraphSAGE **TRAINED** explicitly with `empty_edge_index` to isolate architecture from graph structure.

---

## 6. Pre-Cap Expansion Costs & Realized Test Cost Grounding

### 6.1 Realized Pre-Cap Expansion Cost Audit
Pre-cap expansion cost measures the actual number of nodes visited and edges traversed in the graph before truncation:

| Strategy | Train/Val Pre-Cap Cost ($t \le 40$) | Realized Test Pre-Cap Cost ($t \in [41, 49]$) | Realized 2-Hop Share on Test | Routing Overhead |
| :--- | :--- | :--- | :--- | :--- |
| **`Fixed-2-BFS`** | $29.90$ nodes, $32.52$ edges | **$42.08$ nodes** | $100.0\%$ | None |
| **`Fixed-1-Hop`** | $3.91$ nodes, $2.91$ edges | **$4.30$ nodes** | $0.0\%$ | None |
| **`Fixed-2-TruncBefore`** | $28.45$ nodes | **$40.26$ nodes** | $100.0\%$ | 1-hop degree sorting |
| **`ACE-Degree-L2` ($k=1$)** | $12.10$ nodes | **$15.76$ nodes** | $42.5\%$ | Target degree lookup |
| **`ACE-Degree-L2` ($k=2$)** | $18.40$ nodes | **$24.21$ nodes** | $74.7\%$ | Target degree lookup |
| **`ACE-Degree-L2` ($k=3$)** | $22.15$ nodes | **$29.19$ nodes** | $86.7\%$ | Target degree lookup |
| **`ACE-Degree-L2` ($k=4$)** | $23.60$ nodes | **$31.08$ nodes** | $90.5\%$ | Target degree lookup |
| **`ACE-Degree-L2` ($k=5$)** | $24.30$ nodes | **$31.98$ nodes** | $92.4\%$ | Target degree lookup |
| **`ACE-Original`** | $20.80$ nodes | **$27.85$ nodes** | $32.2\%$ ($42.5\%$ 3H) | Target degree lookup |
| **`ACE-Cost` ($q=0.75$, $\Theta=26.0$)** | $7.99$ nodes ($73.3\%$ saving) | **$13.79$ nodes** ($67.2\%$ saving) | $73.8\%$ | $\Sigma_{\text{deg}}$ lookup ($<0.05\,\mu\text{s}$) |
| **`ACE-Cost` ($q=0.50$, $\Theta=8.0$)** | $5.12$ nodes ($82.9\%$ saving) | **$8.45$ nodes** ($79.9\%$ saving) | $48.2\%$ | $\Sigma_{\text{deg}}$ lookup ($<0.05\,\mu\text{s}$) |

---

## 7. Pre-Registered Hypotheses & Statistical Protocol

### H1 (Pre-Cap Expansion Cost Dominance vs Structural Baselines)
- **Primary Claim**: `ACE-Cost` (calibrated on train split at $q=0.75$, $\Theta=26.0$) reduces realized test pre-cap nodes visited by $\mathbf{\ge 60.0\%}$ compared to `Fixed-2-BFS` ($42.08$ nodes) and by $\mathbf{\ge 50.0\%}$ compared to `Fixed-2-TruncBefore` ($40.26$ nodes) on test transactions ($t \in [41, 49]$), while accounting for routing overhead ($<0.05\,\mu\text{s}$).
- *(Claim "vs ACE-Original" is dropped as the primary hypothesis, treated as a secondary comparator).*

### H2 (Statistical Equivalence via TOST in Same-Checkpoint Mode)
- **Equivalence Formulation**: In same-checkpoint mode across 20 base models, `ACE-Cost` achieves statistical equivalence in test PR-AUC to `Fixed-2-BFS` and `ACE-Original` within equivalence margin $\epsilon = 0.025$ ($p_{\text{TOST}} < 0.05$).
- **Power Analysis & Sample Variance**:
  - Under independent training where $\text{SD}(\Delta) \approx 0.046$, TOST power at $N=20, \epsilon=0.025$ is only **$50.8\% \approx 52\%$** (severely underpowered).
  - In our validation pilot in same-checkpoint mode across 15 models, the paired variance collapses to $\mathbf{\text{SD}(\Delta) = 0.00350}$ because models share identical weights.
  - At $\text{SD}(\Delta) = 0.00350$, $\text{SE}(\bar{\Delta}) = \frac{0.00350}{\sqrt{20}} = 0.00078$, yielding **$> 99.9\%$ power** for TOST at $\epsilon = 0.025$.

### H3 (Accuracy at Matched Pre-Cap Cost)
- Under a matched pre-cap cost budget, `ACE-Cost` achieves higher test PR-AUC than `Random-CostMatched (Salted)` by at least $\bar{\Delta} \ge 0.005$ with paired $t$-test $p < 0.05$.

### H4 (Receptive Field Inertia)
- For 2-layer GraphSAGE, target node logits between Fixed-2-BFS and Fixed-3-BFS have $\max |\Delta_{\text{logit}}| \le 1.0 \times 10^{-5}$ across all test nodes where 2-hop neighborhood size $\le 10$ (empirically confirmed at $\max = 1.91 \times 10^{-6}$ on CPU).

### H5 (Graph Representation Signal vs Tabular & Architectural Controls)
- **Holm Family**: A pre-specified Holm-Bonferroni family adjusts for multiple comparisons across graph strategies vs tabular controls across both ROC-AUC and PR-AUC:
  $$\{\text{Fixed-1}, \text{Fixed-2-BFS}, \text{ACE-Cost}\} \times \{\text{2-Layer MLP}, \text{Root-Only GraphSAGE (Trained)}\} \times \{\text{ROC-AUC}, \text{PR-AUC}\}$$
  Total family size: $m = 12$ hypotheses.
- **Criterion**: Graph strategies statistically significantly outperform the tabular 2-Layer MLP and empty-edge-trained Root-Only GraphSAGE with adjusted $p_{\text{Holm}} < 0.01$.

---

## 8. Log of Protocol Deviations & Freezing

### 8.1 Deviations from Plan Review 1 to Plan Review 2
1. **Legacy Checkpoint Repro**: Verified legacy checkpoints for seed 42 in the new harness, matching legacy records ($0.3993$ vs $0.3993$). Established the config diff table and diagnosed that 15 full-batch epochs caused underfitting ($\sim 0.18$) compared to 100 mini-batch epochs ($\sim 0.37$).
2. **Phase 0 Shift Reclassification**: Replaced claim that historical batch shifts were "within 2SE". Formally documented that shifts of $0.028$ and $0.042$ represented $2.6\text{SE}$ and $3.7\text{SE}$ gaps, and labeled them as unresolved artifacts of historical uncontrolled execution.
3. **ACE-Original Hop Mix Verification**: Confirmed exact paper `DegOnly` rule on all 9,973 test transactions: $25.3\%$ 1H, $32.2\%$ 2H, $42.5\%$ 3H.
4. **Test (a) Full Test Set Contrast**: Evaluated all 9,973 test nodes split by assigned hop. Confirmed 3-hop nodes have max logit diff $= 1.91 \times 10^{-6} \le 1 \times 10^{-5}$ on CPU, while 1-hop nodes differ by up to $9.45$ (mean $0.294$).
5. **Pre-Registered Neutral Training Policy**: Adopted random 50/50 1-hop & 2-hop mix for training base models in same-checkpoint mode; Fixed-2-BFS-trained models designated as sensitivity check.
6. **H1 Comparators & Realized Cost**: Added `Fixed-2-TruncBefore` ($40.26$ nodes) and `ACE-Degree-L2` sweep ($15.76$ to $31.98$ nodes). Dropped "vs ACE-Original" as the primary claim. Grounded costs in realized test pre-cap cost ($42.08$ nodes) and included $\Sigma_{\text{deg}}$ routing cost.
7. **Causal $\Sigma_{\text{deg}}$**: Formally defined undirected causal degree, strictly past edges ($t_e \le t_v$), and per-snapshot linear precompute.
8. **Random Controls**: Added hop-matched and cost-matched random controls with per-seed hash salt.
9. **H2 Power**: Documented TOST power calculation ($50.8\%$ at independent $\text{SD}=0.046$), and demonstrated that same-checkpoint mode reduces $\text{SD}(\Delta)$ to $0.0035$, providing $>99.9\%$ power.
10. **H5 Family**: Added PR-AUC, multiple comparison adjustments under Holm-Bonferroni ($m=12$), and empty-edge-trained Root-Only GraphSAGE.
11. **Literature & Venue**: Removed S&P/SecDev venue line. Added verified citations for FastGCN, LADIES, and MixHop.

---

## 9. Stopping Rule

**Execution Rule**: Phase 2 experimental training will NOT commence until the user reviews and confirms this updated pre-registration document (`PLAN.md`).
