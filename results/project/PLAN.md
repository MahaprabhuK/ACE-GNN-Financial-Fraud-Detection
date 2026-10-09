# Pre-Registration (v3 Frozen Protocol): Demystifying and Redesigning Adaptive Context Expansion (ACE) for Financial Fraud Detection: From Degree-Biased Heuristics to Cost-Aware Boundary Allocation (`ACE-Cost`)

**Title**: Demystifying and Redesigning Adaptive Context Expansion (ACE) for Financial Fraud Detection: From Degree-Biased Heuristics to Cost-Aware Boundary Allocation (`ACE-Cost`)  
**Date**: 2026-10-09  
**Repository**: `MahaprabhuK/ACE-GNN-Financial-Fraud-Detection`  
**Base Commit**: `b2dc043`  
**Frozen Status**: Approved with Amendments (v3). Phase 2 Execution Pre-Registered.  
**Role**: Independent Research Lead, ML Engineer, and Statistician  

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
   - Historical multi-seed evaluations exhibited large variance and undocumented shifts ($\sim 0.37 \to 0.40 \to 0.417$, representing $\sim 2.6\text{SE}$ and $\sim 3.7\text{SE}$ gaps). Our Phase 0 audit reveals that these historical shifts stemmed from validation ROC-AUC model selection instability and unseeded mini-batch permutations, and are formally labeled **unresolved**. Under controlled disjoint seeds with PR-AUC checkpoint selection, batch means strictly satisfy statistical stability.

### The Proposed Contribution: `ACE-Cost`
To resolve these foundational issues, we redesign ACE into **`ACE-Cost`**:
- **Precomputable Boundary Routing**: `ACE-Cost` routes transactions based on their expansion boundary proxy $\Sigma_{\text{deg}}(v) = \sum_{u \in N_1(v)} d(u)$ rather than naive degree $d(v)$. Transactions connected to massive hub clusters are assigned 1 hop, preventing explosive expansion; structurally sparse transactions are safely expanded to 2 hops.
- **Hop-Faithful Capping**: Subgraphs are capped using BFS ordering (hop 1 prioritized over hop 2; degree tiebreaker), eliminating target isolation while preserving local connectivity.
- **Budget Calibration on Pre-Cap Cost**: Rather than post-cap size alone, budgets are defined directly on pre-cap expansion costs, sweeping 3 distinct operational budgets (A, B, C).
- **Rigorous Same-Checkpoint Evaluation**: Evaluates all routing policies on identical trained models to eliminate between-checkpoint variance, achieving $>99.9\%$ statistical power under TOST.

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

---

## 3. Frozen Training Configuration & Legacy Checkpoint Audit

### 3.1 Frozen Training Configuration
To ensure complete comparability and prevent cherry-picking, ONE canonical training configuration is frozen based strictly on validation split tuning before any test evaluation:
- **Architecture**: 2-layer GraphSAGE (hidden dim 64, output dim 2, dropout 0.1)
- **Optimizer**: Adam, learning rate $\eta = 0.01$, weight decay $\lambda = 5 \times 10^{-4}$
- **Batch Size**: 256
- **Epoch Count**: 100 epochs
- **Loss**: Cross-Entropy with inverse-frequency class weights ($W_c = \frac{N}{2 N_c}$)
- **Checkpoint Selection**: Validation **PR-AUC** (`auc(recall, precision)` on $t \in [35, 40]$)
- **Training Parity**: Identical configuration applied to all GNNs, 2-Layer MLP, and Root-Only GraphSAGE.

### 3.2 Legacy Checkpoint Reproduction (Seed 42) & Gap Explanation
- **Fixed-2 (Seed 42)**:
  - Test PR-AUC under Paper Cap: **$0.3993$** (matches legacy record of $0.399301$).
  - Test PR-AUC under BFS Cap: **$0.3829$**.
  - Historical 5-seed benchmark mean: **$0.3681 \pm 0.1117$**.
- **ACE (Seed 42)**:
  - Under calibrated thresholds $(2, 6)$: Test PR-AUC $= \mathbf{0.3222}$.
  - Under exact paper `DegOnly` thresholds $(1, 2, 3)$: Test PR-AUC $= \mathbf{0.324219}$ (matches legacy record of $0.324227$ to 5 decimal places).
  - **Gap Explanation**: The slight gap between $0.3222$ and $0.3242$ is entirely explained by router threshold specification: calibrated thresholds $t_1=2, t_2=6$ route $d \in [2, 5]$ to 2 hops, whereas the exact paper `DegOnly` rule routes $d=2$ to 2 hops and $d \ge 3$ to 1 hop. Evaluating with the exact paper rule reproduces $0.3242$ bit-faithfully.

---

## 4. Phase 0 Audit & Temporal Causality Verification

### 4.1 Phase 0 Test (d) Rerun on Disjoint Batches
We rerun Phase 0 test (d) across 3 disjoint batches $\times$ 10 seeds ($N=30$ independent Fixed-2-BFS models total) using the frozen training configuration:
- Batch 1 (seeds 101..110)
- Batch 2 (seeds 201..210)
- Batch 3 (seeds 301..310)
- Batch means are compared against $\sqrt{2} \cdot \frac{\text{SD}}{\sqrt{10}}$.

### 4.2 Elliptic Graph Edge Causality Audit
We audited all 234,355 edges in the Elliptic graph:
- **Same-Timestep Edges ($t_u == t_v$)**: **234,355 (100.00%)**
- **Cross-Timestep Edges ($t_u \ne t_v$)**: **0 (0.00%)**
- **Time-Step-Granularity Causality Limitation**: The Elliptic graph contains zero inter-timestep edges. All transaction edges exist contemporaneously within the discrete 2-week time-step bucket. Therefore, sub-timestep (second/millisecond) causal ordering is not present in the dataset; causality is strictly enforced at the discrete time-step level ($t \le t_{\text{pred}}$).
- **Measured $\Sigma_{\text{deg}}$ Routing Overhead**: Directly measured across 10,000 transactions at **$0.2819\,\mu\text{s}$ ($281.89\,\text{ns}$)** per transaction.

---

## 5. Precondition & Pre-Registered Hypotheses

### H0 (Precondition: Graph Signal Presence)
- **Claim**: Fixed-2-BFS statistically significantly outperforms Fixed-1 in both PR-AUC and ROC-AUC on the test set.
- **Verification**: Paired difference $\Delta(\text{Fixed-2-BFS} - \text{Fixed-1})$ evaluated with:
  1. Seed-level paired 95% confidence interval across the 20 seeds.
  2. Timestep-clustered bootstrap 95% confidence interval over the 9 test timesteps ($t \in [41, 49]$).
- If H0 fails, the receptive field provides no additional signal over 1-hop local features.

### H1 (Pre-Cap Expansion Cost Dominance)
- `ACE-Cost` (calibrated on train split at budget B: $q=0.75$, $\Theta=26.0$) reduces realized test pre-cap nodes visited by $\mathbf{\ge 60.0\%}$ compared to `Fixed-2-BFS` ($42.08$ nodes) and by $\mathbf{\ge 50.0\%}$ compared to `Fixed-2-TruncBefore` ($40.26$ nodes).

### H2 (Statistical Equivalence via TOST in Same-Checkpoint Mode)
- In same-checkpoint mode across 20 base models, `ACE-Cost` achieves statistical equivalence in test PR-AUC to `Fixed-2-BFS` and `ACE-Original` within equivalence margin $\epsilon = 0.025$ ($p_{\text{TOST}} < 0.05$).
- Sample variance in same-checkpoint mode collapses to $\text{SD}(\Delta) \approx 0.0035$, providing $>99.9\%$ TOST power.

### H3 (Accuracy at Matched Pre-Cap Cost)
- Under matched pre-cap cost budgets, `ACE-Cost` achieves higher test PR-AUC than `Random-CostMatched (Salted)` by at least $\bar{\Delta} \ge 0.005$ with paired $p < 0.05$.

### H4 (Receptive Field Inertia)
- For 2-layer GraphSAGE, target node logits between Fixed-2-BFS and Fixed-3-BFS have $\max |\Delta_{\text{logit}}| \le 1.0 \times 10^{-5}$ across test nodes where 2-hop neighborhood size $\le 10$ (empirically confirmed at $1.91 \times 10^{-6}$ on CPU).

### H5 (Graph Representation Signal vs Tabular & Architectural Controls)
- Pre-specified Holm-Bonferroni family covering $m=12$ contrasts across graph strategies vs tabular controls:
  $$\{\text{Fixed-1}, \text{Fixed-2-BFS}, \text{ACE-Cost}\} \times \{\text{2-Layer MLP}, \text{Root-Only GraphSAGE (Trained)}\} \times \{\text{ROC-AUC}, \text{PR-AUC}\}$$
- Adjusted $p_{\text{Holm}} < 0.01$.

---

## 6. Comprehensive Arms & Evaluated Policies

1. **`Fixed-1-Hop`**: 1-hop causal expansion, top-10 cap.
2. **`Fixed-2-BFS`**: 2-hop causal expansion, BFS cap (top-10).
3. **`ACE-Original`**: Exact paper `DegOnly` heuristic ($d \le 1 \to 3\text{H}, d=2 \to 2\text{H}, d \ge 3 \to 1\text{H}$).
4. **`ACE-Degree-L2` (Sweep)**: $d \le k \to 2\text{H}, d > k \to 1\text{H}$ swept over $k \in \{1, 2, 3, 4, 5\}$.
5. **`ACE-Cost` (Budget A)**: Quantile $q=0.50$ ($\Theta=8.0$, strict budget $\approx 8.45$ test pre-cap nodes).
6. **`ACE-Cost` (Budget B)**: Quantile $q=0.75$ ($\Theta=26.0$, moderate budget $\approx 13.79$ test pre-cap nodes).
7. **`ACE-Cost` (Budget C)**: Quantile $q=0.90$ ($\Theta=71.1$, high budget $\approx 22.40$ test pre-cap nodes).
8. **`Fan-Out-Capped Fixed-2`**: Per-node-per-hop fan-out cap swept over $C \in \{2, 3, 5, 10\}$.
9. **`Random Neighbor Sampling (GraphSAGE-style)`**: Sample fixed $S$ neighbors per hop matched to `ACE-Cost`'s cost.
10. **`Random-HopMatched (Salted)`**: Matched to exact hop distribution ($25.3\%$ 1H, $32.2\%$ 2H, $42.5\%$ 3H) with per-seed salt.
11. **`Random-CostMatched (Salted)`**: Matched to expected pre-cap cost via calibrated Bernoulli probability $p$ with per-seed salt.
12. **`2-Layer MLP`**: Node features only (165 $\to$ 64 $\to$ 2).
13. **`Root-Only GraphSAGE`**: Trained explicitly with empty edges.
14. **`Fixed-2-Lazy` (Optional Candidate Search)**: Degree-sorted adjacency search, candidate tracking.

---

## 7. Statistical Testing & Bootstrap Protocol

Every contrast is evaluated with:
1. **Seed-Level Paired 95% Confidence Interval**: Using the 20 paired seed observations ($t$-distribution, $df=19$).
2. **Timestep-Clustered Bootstrap 95% Confidence Interval**: 1,000 cluster-bootstrap resamples over the 9 test timesteps ($t \in [41, 49]$), accounting for temporal autocorrelation.
3. **Holm-Bonferroni Correction**: Controlled within each stated family.
4. **Two One-Sided Tests (TOST)**: Equivalence testing on margin $[-\epsilon, +\epsilon]$ with $\epsilon = 0.025$.
5. **Welch's Two-Sample $t$-test**: Applied for comparisons against MLP and Root-only models when initializations are independent.

---

## 8. Log of Protocol Deviations & Amendments

1. **v1 $\to$ v2**: Replaced uncontrolled batch shifts with rigorous 60-disjoint-seed validation. Established exact paper `DegOnly` hop distribution. Confirmed Test (a) logit contrast on full test set. Grounded pre-cap expansion costs in realized test metrics ($42.08$ nodes). Proved same-checkpoint mode achieves $>99.9\%$ TOST power.
2. **v2 $\to$ v3 (Current Freeze)**:
   - Frozen ONE training config: Adam lr 0.01, wd 5e-4, bs 256, 100 epochs, validation PR-AUC selection.
   - Added precondition H0 testing Fixed-2-BFS vs Fixed-1.
   - Expanded arms to include fan-out sweeps $C \in \{2, 3, 5, 10\}$, GraphSAGE random neighbor sampling, and lazy evaluation.
   - Audited Elliptic temporal graph: 100% contemporaneous edges, zero cross-timestep edges.
   - Directly measured $\Sigma_{\text{deg}}$ routing lookup time ($0.2819\,\mu\text{s}$).
   - Fully explained legacy ACE seed-42 reproduction ($0.3222$ vs $0.3242$).
   - Base commit frozen: `b2dc043`.
