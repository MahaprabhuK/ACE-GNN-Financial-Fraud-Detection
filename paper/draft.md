# Adaptive Context Expansion: An Applied Systems Framework for Efficient Temporal Graph Neural Network Fraud Detection

# Section I: Introduction

## A. Motivation: Real-Time Latency vs. Structural Context in Financial Fraud Detection
Financial institutions and transaction-settlement platforms process high-velocity streams of payment activity, where automated surveillance systems must rapidly distinguish legitimate commerce from illicit financial flows, such as money laundering, ransomware settlements, and fraudulent fund dispersion [1]. While conventional machine learning models operate primarily on tabular entity features (e.g., transaction volumes, account ages, and velocity counts), financial crime inherently manifests as relational structures. Fraudulent activity can involve relational patterns across transaction networks [1].

Graph Neural Networks (GNNs) provide an expressive inductive framework for this domain by recursively aggregating feature representations across graph neighborhoods [2]–[4]. By capturing money-flow connectivity, GNNs can represent structural relationships that are invisible to tabular classifiers operating strictly on isolated node attributes. However, the operational demands of transaction surveillance impose stringent constraints on decision latency. Transaction-surveillance systems operate under latency constraints, making inference efficiency an important practical consideration. While relational context can improve classification metrics, expanding multi-hop graph neighborhoods incurs substantial computational latency, creating an operational tension between capturing relational depth and maintaining high-throughput inference.

## B. Operational Problem with Uniform Multi-Hop Context
In standard GNN deployments, the depth of neighborhood expansion is governed by a static hyperparameter: an $L$-layer network aggregates information across a fixed $L$-hop radius for every node in the graph [2]–[4]. In financial transaction graphs, applying a uniform multi-hop expansion creates significant computational inefficiencies.

First, in transaction graphs with heterogeneous node connectivity, uniform multi-hop expansion can produce substantially different neighborhood sizes. Applying uniform multi-hop expansion (e.g., fixed 3-hop context) causes substantial neighborhood expansion around high-degree hub accounts, dramatically increasing the number of edges and nodes that must be materialized, transferred to device memory, and processed through neural layers. Second, this computational expenditure is distributed uniformly, regardless of whether an individual transaction requires extensive context. Forcing uniform 3-hop expansion across all transactions wastes memory bandwidth and arithmetic operations on routine instances, inflating both mean and tail latency.

Conversely, restricting the model to a fixed 1-hop neighborhood avoids computational overhead but starves structurally complex transactions of the broader context necessary to trace multi-step dispersion legs. The central operational challenge is that context requirements vary across individual transactions, whereas standard GNN architectures enforce uniform context depth globally.

## C. Research Gap and Positioning of ACE
To address the inefficiency of static receptive fields, prior research has investigated adaptive receptive-field and dynamic-hop selection mechanisms in GNNs. Notable works include GeniePath [5], which learns breadth- and depth-exploration paths via attention and recurrent gating; GRARF [6], which trains reinforcement-learning agents to select discrete multi-hop subgraphs to combat over-smoothing; STAR-GNN [7], which incorporates structural representations of induced subgraphs; Selective-Hop GNN [8], which filters multi-hop features to address graph heterophily; and ADRP-GNN [9], which employs a neural meta-learner over monolayer multi-hop convolutions.

These prior works establish that dynamic context selection is an active and validated research direction. However, these approaches couple context selection with the learning architecture and its training procedure, whereas ACE is designed as an external routing module that can wrap standard GNN backbones. Furthermore, these models were largely developed to address representational challenges, such as over-smoothing or heterophily on academic citation networks, rather than optimizing inference latency and subgraph context size under temporal constraints.

In this work, we investigate **Adaptive Context Expansion (ACE)** as an applied, system-level context-routing front-end for temporal financial fraud detection. Rather than proposing a new neural message-passing architecture or learning a parameterized routing policy, ACE is formulated as an external, rule-based pre-extraction module that operates upstream of standard, unmodified GNN backbones (including GCN [2], GraphSAGE [3], and GAT [4]). ACE computes a closed-form structural complexity score based on local topological deficits—specifically, a linear combination of degree deficit and 1-hop clustering density deficit—with zero trainable routing parameters. Based on training-set percentile thresholds, ACE dynamically routes each transaction to an induced 1-, 2-, or 3-hop temporal transaction subgraph prior to GNN forward execution.

Our investigation evaluates whether an external, zero-parameter structural heuristic can reduce inference latency and context size while preserving detection efficacy under a leak-free temporal evaluation protocol.

## D. Contributions
We evaluate the ACE framework on the public Elliptic Bitcoin transaction benchmark [1] under a strict temporal split: Train on Timestamps 1–34 (29,894 transactions), Validation on Timestamps 35–40 (6,697 transactions), and Test on Timestamps 41–49 (9,973 labeled transactions). ACE complexity threshold calibration is performed strictly on training data (Timestamps 1–34); model selection (checkpoint saving) is governed by validation performance (Timestamps 35–40). Test data is evaluated in a single pass under zero future-edge lookahead.

Across 45 trained model checkpoints in Phase 3A (evaluating GCN, GraphSAGE, and GAT across five fixed random seeds: 42, 123, 456, 789, and 2024), ACE shows a reported mean end-to-end inference latency reduction of **60%–66%** [UNVERIFIED: node reduction is only 18.2%; see latency audit] relative to fixed 3-hop expansion, achieving a mean reported latency of **1.40 ms** on GraphSAGE (compared to 4.17 ms for Fixed-3-Hop) and **2.16 ms** on GCN (compared to 6.30 ms for Fixed-3-Hop). ACE reduces the average number of nodes processed per transaction from **10.08 to 8.25**, by routing 57.6% of test transactions to 1-hop (25.61%) or 2-hop (31.96%) context, with 42.43% routed to 3-hop context.

On GraphSAGE, detection accuracy is comparable, with architecture-dependent differences (**0.3977 ± 0.0543** for ACE vs. **0.4070 ± 0.1030** for Fixed-3-Hop), showing lower observed std across 5 seeds (not tested). A separate 15-checkpoint control experiment in Phase 3B shows that degree/density routing is not consistently better than a matched random hop distribution; the efficiency gain comes from the hop distribution itself.

However, our empirical audit also establishes critical operational boundaries: ACE does not universally improve detection accuracy across all architectures. On GraphSAGE, Fixed-3-Hop achieves a comparable mean PR-AUC (0.4070 vs. 0.3977); on GAT, Fixed-1-Hop achieves higher mean PR-AUC than both Fixed-3-Hop and ACE (0.3463 ± 0.0509 vs. 0.3205 ± 0.0655 and 0.3082 ± 0.0832, respectively); and on tabular node features alone, an edge-free Multilayer Perceptron (MLP) baseline achieves **0.3831 ± 0.0782 PR-AUC** (5 seeds), compared to the top-performing GNN configuration (GraphSAGE Random-matched: **0.4380 ± 0.0409**) and GraphSAGE ACE (**0.3977 ± 0.0543**). Thus, ACE is positioned strictly as an applied efficiency optimization for graph pipelines, rather than a universal accuracy maximizer.

The contributions of this work are:
- **The Adaptive Context Expansion (ACE) Framework:** We formulate an external, rule-based context-routing mechanism that calculates an interpretable structural complexity score from local degree and density deficits, dynamically routing transactions to 1-, 2-, or 3-hop temporal transaction subgraphs with zero routing parameters and wrapping standard, unmodified GNN backbones.
- **Strict Multi-Seed Temporal Evaluation:** Across 45 model checkpoints trained over five random seeds under strict zero-lookahead temporal controls on the Elliptic benchmark, ACE shows a reported mean latency reduction of 60%–66% [UNVERIFIED: node reduction is only 18.2%; see latency audit] (reaching 1.40 ms on GraphSAGE) and context size reduction of 18.2% relative to fixed 3-hop expansion, while GraphSAGE detection accuracy remains comparable, with architecture-dependent differences and lower observed std across 5 seeds (not tested).
- **Controlled Ablation and Architectural Boundary Analysis:** Through a 15-checkpoint matched-distribution random-routing ablation, we show that degree/density routing is not consistently better than a matched random hop distribution; the efficiency gain comes from the hop distribution itself. On feature-only node attributes, an MLP baseline achieves **0.3831 ± 0.0782 PR-AUC** (5 seeds), vs **0.4380 ± 0.0409** for the best GNN configuration (GraphSAGE Random-matched) and **0.3977 ± 0.0543** for GraphSAGE ACE.

---

# Section II: Related Work

## A. Graph Neural Networks for Financial Fraud Detection
Graph Neural Networks (GNNs) provide an expressive framework for modeling relational systems by recursively passing and aggregating neural messages across local neighborhoods [2]–[4]. In financial applications, transactions, accounts, and payment entities form graph structures where fraudulent behavior often spans multiple interconnected entities [1]. Foundational architectures represent distinct approaches to neighborhood aggregation: Graph Convolutional Networks (GCN) compute isotropic, degree-normalized convolutions over immediate neighborhoods [2]; GraphSAGE introduces inductive spatial aggregation functions, such as mean or pooling operators, capable of generalizing across unseen nodes [3]; and Graph Attention Networks (GAT) incorporate anisotropic self-attention mechanisms to assign learnable importance weights to individual neighbor connections [4].

Weber et al. introduced the Elliptic Bitcoin transaction dataset comprising 203,769 transactions and 234,355 directed payment edges partitioned over 49 chronological time steps, and evaluated GCN-based approaches for financial fraud detection [1]. Their work benchmarked GCNs against traditional machine learning classifiers, demonstrating that graph message passing can extract informative relational signals from transaction topologies [1]. However, subsequent empirical analyses have observed that the comparative advantage of GNNs over tabular baselines is domain-dependent, with tabular models remaining highly competitive when informative entity-level features are fully observed [1]. In this work, we evaluate GCN, GraphSAGE, and GAT on the Elliptic transaction benchmark under a strict temporal split protocol to benchmark how structural context affects both detection accuracy and inference efficiency.

## B. Adaptive Receptive Fields and Dynamic-Hop GNNs
Standard GNN architectures employ fixed receptive fields, wherein an $L$-layer model uniformly aggregates an $L$-hop neighborhood for every node [2]–[4]. To overcome the rigidity of fixed neighborhood depths, a substantial body of literature has developed adaptive receptive-field and dynamic-hop selection mechanisms:

1. **GeniePath [5]:** Liu et al. introduced GeniePath, an adaptive path layer designed to explore multi-hop graph structures. The model employs a dual-stage mechanism combining parameterized attention for breadth exploration (determining neighborhood importance) with recurrent gating units (LSTM-style gates) for depth exploration, adaptively regulating signals across successive hop distances. GeniePath was evaluated across standard citation graphs (Cora, Citeseer, Pubmed), protein-protein interaction (PPI) networks, social networks (BlogCatalog), and an industrial Alipay account-device network for malicious account detection [5].
2. **GRARF [6]:** Ma et al. proposed GCN with Reinforced Adaptive Receptive Fields (GRARF) to address over-smoothing and structural noise. Unlike soft attention mechanisms that compute continuous weights over all neighbors, GRARF constructs discrete adaptive receptive fields by training a reinforcement-learning agent (via policy optimization) to discretely select a subset of informative nodes within multi-hop neighborhoods during message passing. The method was evaluated on semi-supervised node classification benchmarks including Cora and Citeseer [6].
3. **STAR-GNN [7]:** Ma et al. developed STAR-GNN (Structure-aware Adaptive Receptive Field GNN) to preserve topological characteristics during neighborhood aggregation. The architecture adaptively determines receptive fields by explicitly encoding both the local tree-like structure and the induced subgraph topology of the central node within dedicated message-passing operations. STAR-GNN was evaluated on academic node classification benchmarks [7].
4. **Selective-Hop GNN [8]:** Yan et al. formulated Selective-Hop Graph Neural Networks, focusing on semi-supervised node classification across homophilic and heterophilic graphs. Selective-Hop adaptively filters and aggregates information from multi-hop neighbors through parameterized neural weighting functions, selectively attenuating irrelevant connections to mitigate over-smoothing and label heterogeneity. The framework was evaluated across eight benchmark datasets of varying heterophily [8].
5. **ADRP-GNN [9]:** Gao et al. proposed Adaptive Receptive Field Graph Neural Networks (ADRP-GNN) to resolve the tension between receptive field expansion and over-smoothing. ADRP-GNN employs a monolayer multi-hop convolution (MuGC) coupled with an internal neural Meta Learner that dynamically selects node-specific aggregation depths, enabling flexible receptive-field tuning without stacking deep layer hierarchies. The approach was evaluated on standard node classification benchmarks [9].

These foundational contributions establish that dynamic context selection is an established, technically diverse field within graph representation learning. Importantly, none of the aforementioned methods [5]–[9] were evaluated on the temporal Elliptic Bitcoin dataset.

## C. Efficiency and Context-Selection Perspective
The existing body of adaptive receptive-field research [5]–[9] primarily approaches dynamic context from an architectural representation perspective. In these methods, adaptive selection is integrated directly into the neural message-passing equations: GeniePath couples attention with recurrent gates [5], GRARF optimizes a reinforcement-learning policy agent [6], STAR-GNN introduces specialized structural encoding layers [7], Selective-Hop applies parameterized feature filters [8], and ADRP-GNN trains an internal meta-learner [9]. These mechanisms focus on representational objectives, such as alleviating over-smoothing, handling heterophily, or learning discriminative subgraph embeddings.

In contrast, the Adaptive Context Expansion (ACE) framework approaches context selection from an operational systems perspective. Rather than modifying the underlying GNN equations or learning an internal routing policy, ACE is explicitly designed to decouple context routing from the downstream backbone architecture. ACE functions as an external pre-extraction front-end with zero trainable routing parameters. It computes a closed-form structural complexity score derived from two local graph statistics—normalized degree deficit and 1-hop clustering density deficit—and partitions incoming transactions into discrete 1-, 2-, or 3-hop temporal transaction subgraphs using static percentile thresholds derived strictly from the training set.

Because context selection occurs entirely upstream of model execution, ACE leaves the internal message-passing formulation of the downstream model unchanged. Standard, unmodified GCN, GraphSAGE, or GAT backbones can be executed directly on the dynamically extracted subgraphs without custom neural layers or co-training a routing policy.

## D. Positioning of ACE
ACE is not presented as a new adaptive-hop concept or a new GNN architecture. Its contribution is the empirical evaluation of an external, rule-based structural context router as an efficiency-oriented front-end for temporal financial transaction graphs.

This investigation specifically examines whether decoupling context routing from neural message passing via a simple, non-learned structural heuristic can reduce context size and end-to-end inference latency while retaining detection efficacy. To isolate the empirical effects of structural context routing, our evaluation systematically compares three context configurations:
- **Fixed-1-Hop:** Uniform 1-hop expansion for all transactions.
- **Fixed-3-Hop:** Uniform 3-hop expansion for all transactions.
- **ACE Adaptive:** Dynamic 1-, 2-, or 3-hop expansion determined by the structural complexity heuristic.

These configurations are benchmarked across three standard GNN backbones (**GCN**, **GraphSAGE**, and **GAT**) under a strict three-way temporal split (Train: Timestamps 1–34, Validation: 35–40, Test: 41–49) over five random seeds. Furthermore, the evaluation incorporates a matched-distribution random-routing control to examine whether structural complexity routing exhibits distinct empirical behavior from random context allocation.

---

# Section III: Problem Formulation

## A. Temporal Transaction Graph
We model the financial transaction system as a directed temporal graph $\mathcal{G} = (\mathcal{V}, \mathcal{E}, \mathcal{T})$, where:
- $\mathcal{V}$ is the set of transactions (nodes), with total count $|\mathcal{V}| = 203,769$.
- $\mathcal{E} \subseteq \mathcal{V} \times \mathcal{V}$ is the set of directed payment edges, with total count $|\mathcal{E}| = 234,355$, where directed edge $(u, w) \in \mathcal{E}$ indicates a transaction output of $u$ serving as an input to $w$.
- $\mathcal{T} = \{1, 2, \dots, T_{\max}\}$ is a discrete set of chronological time steps ($T_{\max} = 49$).

Each transaction $v \in \mathcal{V}$ is characterized by three distinct components:
1. **Timestamp:** An observation time step $t(v) \in \mathcal{T}$.
2. **Node Features:** A feature vector $\mathbf{x}_v \in \mathbb{R}^{d}$ ($d = 165$), comprising local transaction properties (e.g., input/output counts, transaction fees) and aggregated 1-hop neighborhood features computed at the time of dataset generation [1].
3. **Class Label:** A ground-truth classification label $y_v \in \{-1, 0, 1\}$, where $y_v = 1$ denotes an illicit transaction, $y_v = 0$ denotes a licit transaction, and $y_v = -1$ denotes an unlabeled transaction (unlabeled instances represent background graph structure whose labels are unverified).

To evaluate generalization in an operational setting where models must predict future transactions from historical activity, the dataset is partitioned chronologically into three non-overlapping temporal sets:
- **Training Set ($\mathcal{V}_{\text{train}}$):** Transactions occurring in time steps $1 \le t(v) \le 34$ ($29,894$ labeled transactions).
- **Validation Set ($\mathcal{V}_{\text{val}}$):** Transactions occurring in time steps $35 \le t(v) \le 40$ ($6,697$ labeled transactions).
- **Test Set ($\mathcal{V}_{\text{test}}$):** Transactions occurring in time steps $41 \le t(v) \le 49$ ($9,973$ labeled transactions).

The test period $\mathcal{V}_{\text{test}}$ is strictly held out. Test labels are never observed during feature normalization, class-loss weighting, model parameter optimization, structural complexity calibration, or context routing.

## B. Fixed-Hop Context Extraction
For a target transaction $v$ observed at time step $t(v)$, temporal neighbor traversal requires that no node $u$ with observation time $t(u) > t(v)$ may be traversed.

We distinguish between two structural concepts:
1. **Recursive Temporal $h$-Hop Neighborhood ($\mathcal{N}_h(v)$):** The set of all nodes reachable within $h$ undirected steps under the temporal restriction. Let $\mathcal{N}_1(v)$ denote the immediate temporal 1-hop neighbors of $v$:
   $$\mathcal{N}_1(v) = \left\{ u \in \mathcal{V} \setminus \{v\} \;\middle|\; ((u, v) \in \mathcal{E} \lor (v, u) \in \mathcal{E}) \land t(u) \le t(v) \right\}$$
   Recursively, the temporal $h$-hop neighborhood $\mathcal{N}_h(v)$ for $h \in \{1, 2, 3\}$ is defined as:
   $$\mathcal{N}_h(v) = \mathcal{N}_{h-1}(v) \cup \left\{ w \in \mathcal{V} \setminus \mathcal{N}_{h-1}(v) \;\middle|\; \exists u \in \mathcal{N}_{h-1}(v) \text{ s.t. } ((u, w) \in \mathcal{E} \lor (w, u) \in \mathcal{E}) \land t(w) \le t(v) \right\}$$

2. **Implementation-Level Extracted Subgraph ($\mathcal{G}_{\text{sub}}(v)$):** To bound neighborhood expansion on high-degree nodes, the implementation applies degree-based truncation. Neighbors in $\mathcal{N}_h(v)$ are ranked by degree in descending order, selecting at most the top $k = 10$ nodes:
   $$\mathcal{V}_{\text{top-}k}(v) = \text{TopK}_{u \in \mathcal{N}_h(v)}(\text{deg}(u), \; k=10)$$
   The implementation-level node set is $\mathcal{V}_{\text{sub}}(v) = \{v\} \cup \mathcal{V}_{\text{top-}k}(v)$, and the extracted subgraph $\mathcal{G}_{\text{sub}}(v) = (\mathcal{V}_{\text{sub}}(v), \mathcal{E}_{\text{sub}}(v))$ is the induced subgraph over these selected nodes.

All reported context-size measurements (node count $N(v) = |\mathcal{V}_{\text{sub}}(v)|$ and edge count $M(v) = |\mathcal{E}_{\text{sub}}(v)|$) correspond directly to these implementation-level extracted subgraphs after degree truncation, rather than the unconstrained recursive neighborhood.

The standard fixed-hop baselines apply a uniform context depth across all target transactions:
- **Fixed-1-Hop:** $h(v) = 1$ for every target transaction $v \in \mathcal{V}$.
- **Fixed-3-Hop:** $h(v) = 3$ for every target transaction $v \in \mathcal{V}$.

Fixed-hop extraction forces identical context depth globally, regardless of variation in local graph structure across transactions.

## C. Adaptive Context-Routing Objective
The design objective of Adaptive Context Expansion (ACE) is to replace static context assignment with a dynamic routing function $h(v)$:
$$h(v) \in \{1, 2, 3\}$$
that assigns an instance-specific context depth to each target transaction $v$ based on its local structural properties.

The design goal is to minimize average context size $\mathbb{E}[N(v)]$ and end-to-end inference latency $L(v)$ by allowing transactions to be routed to shallow context ($h=1$ or $h=2$) while assigning $h=3$ to transactions receiving higher structural complexity scores. Rather than formulating this as an internal optimization problem solved via gradient descent or reinforcement learning during training, ACE implements this objective as a decoupled, closed-form heuristic evaluated prior to neural forward execution.

## D. Structural Complexity Score
To determine the routing decision $h(v)$ without trainable routing parameters, ACE calculates a scalar structural complexity score $C(v) \in [0, 1]$ for each target transaction $v$ based on two local topological features:

1. **Normalized Degree Deficit ($1 - x_{\text{deg}}(v)$):** Let $\text{deg}(v)$ denote the total degree (in-degree plus out-degree) of node $v$ in $\mathcal{G}$. The normalized degree score is:
   $$x_{\text{deg}}(v) = \min\left( \frac{\text{deg}(v)}{10.0}, \; 1.0 \right)$$
   The degree deficit is $(1 - x_{\text{deg}}(v))$. Nodes with low degrees have high deficits, indicating limited immediate local connectivity.

2. **Neighborhood Density Deficit ($1 - x_{\text{density}}(v)$):** For target node $v$, let $\mathcal{N}_1(v)$ be its temporal 1-hop neighborhood. The local 1-hop neighborhood density $x_{\text{density}}(v)$ is computed as the undirected graph density of the induced subgraph over $\mathcal{N}_1(v)$:
   $$x_{\text{density}}(v) = \begin{cases} 
   \dfrac{2 \cdot |\mathcal{E}(\mathcal{G}[\mathcal{N}_1(v)])|}{|\mathcal{N}_1(v)| \cdot (|\mathcal{N}_1(v)| - 1)}, & \text{if } |\mathcal{N}_1(v)| > 1 \\[8pt]
   0.0, & \text{if } |\mathcal{N}_1(v)| \le 1
   \end{cases}$$
   where $\mathcal{E}(\mathcal{G}[\mathcal{N}_1(v)])$ is the set of edges in the undirected induced subgraph on $\mathcal{N}_1(v)$. The density deficit is $(1 - x_{\text{density}}(v))$.

The composite structural complexity score $C(v)$ is computed as a fixed linear combination:
$$C(v) = 0.70 \cdot (1 - x_{\text{deg}}(v)) + 0.30 \cdot (1 - x_{\text{density}}(v))$$
The score $C(v)$ is a rule-based structural metric derived strictly from graph topology; it contains zero learned weights and requires zero label information.

To map continuous complexity scores $C(v)$ to discrete hop depths, ACE uses two threshold boundaries, $T_1$ and $T_2$:
$$h(v) = \begin{cases}
1, & \text{if } C(v) < T_1 - \text{tol} \\
2, & \text{if } T_1 - \text{tol} \le C(v) < T_2 - \text{tol} \\
3, & \text{if } C(v) \ge T_2 - \text{tol}
\end{cases}$$
where $\text{tol} = 10^{-6}$ provides a numerical tolerance boundary against floating-point truncation.

The routing implementation uses fixed threshold values $T_1=0.8600$ and $T_2=0.9300$, calibrated from the training complexity distribution (corresponding to the P40 and P70 percentiles of $C(v)$ on $\mathcal{V}_{\text{train}}$). These threshold values remain fixed across validation and testing.

## E. End-to-End Evaluation Target
The empirical evaluation evaluates the operational trade-off between fraud detection accuracy and computational efficiency across two sets of metrics:

1. **Detection Performance:**
   - **PR-AUC (Average Precision):** Area under the Precision-Recall curve, the primary detection metric under severe class imbalance (~10% illicit).
   - **ROC-AUC:** Area under the Receiver Operating Characteristic curve.
   - **Recall & F1 Score:** Minority-class (illicit) detection coverage and harmonic mean at decision threshold $\tau = 0.5$.

2. **Computational Efficiency:**
   - **Mean Inference Latency ($\bar{L}$):** Average end-to-end wall-clock time in milliseconds to evaluate a single transaction:
     $$L(v) = t_{\text{context}}(v) + t_{\text{data}}(v) + t_{\text{infer}}(v)$$
     comprising context extraction ($t_{\text{context}}$), tensor batch collation ($t_{\text{data}}$), and model forward execution ($t_{\text{infer}}$).
   - **P95 Latency ($L_{95}$):** 95th-percentile inference latency, measuring tail behavior.
   - **Average Context Size:** Mean processed node count $\bar{N} = \frac{1}{|\mathcal{V}_{\text{test}}|} \sum_{v} N(v)$ and edge count $\bar{M} = \frac{1}{|\mathcal{V}_{\text{test}}|} \sum_{v} M(v)$ of the implementation-level extracted subgraphs.

The framework evaluates empirical efficiency gains; it does not claim theoretical asymptotic speedups over worst-case graph search.

## F. Leakage-Free Evaluation Constraint
To guarantee methodological validity, all experiments strictly adhere to four leakage controls:
1. **Temporal Observation Constraint:** For any target transaction $v$, subgraph extraction and temporal neighbor traversal restrict candidate edges to those satisfying $t(u) \le t(v)$. No edges or nodes with time steps $> t(v)$ are included in context graphs.
2. **Training-Only Threshold Calibration:** Complexity thresholds $T_1 = 0.8600$ and $T_2 = 0.9300$ are calibrated exclusively from the training distribution $\mathcal{V}_{\text{train}}$ and frozen prior to validation and testing.
3. **Validation-Only Model Selection:** Model hyperparameters and checkpoint saving are governed strictly by peak validation ROC-AUC on $\mathcal{V}_{\text{val}}$ (Timestamps 35–40).
4. **Single-Pass Test Evaluation:** The held-out test set $\mathcal{V}_{\text{test}}$ (Timestamps 41–49) is evaluated exactly once per trained checkpoint with no test-time tuning, threshold adjustment, or label exposure.

---

# References
- **[1] M. Weber, G. Domeniconi, J. Chen, D. K. I. Weidele, C. Bellei, T. Robinson, and M. Shen,** "Anti-money laundering in bitcoin: Experimenting with graph convolutional networks for financial fraud detection," in *Proc. ACM SIGKDD Workshop Anomaly Detection in Finance*, 2019, arXiv:1908.02591.
- **[2] T. N. Kipf and M. Welling,** "Semi-supervised classification with graph convolutional networks," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2017.
- **[3] W. L. Hamilton, R. Ying, and J. Leskovec,** "Inductive representation learning on large graphs," in *Proc. Adv. Neural Inf. Process. Syst. (NeurIPS)*, 2017, pp. 1024–1034.
- **[4] P. Veličković, G. Cucurull, A. Casanova, A. Romero, P. Liò, and Y. Bengio,** "Graph attention networks," in *Proc. Int. Conf. Learn. Representations (ICLR)*, 2018.
- **[5] Z. Liu, C. Chen, L. Li, J. Zhou, X. Li, L. Song, and Y. Qi,** "GeniePath: Graph neural networks with adaptive receptive paths," in *Proc. AAAI Conf. Artif. Intell. (AAAI)*, vol. 33, no. 1, 2019, pp. 4424–4431.
- **[6] X. Ma, Z. Li, L. Xu, G. Song, Y. Li, and C. Shi,** "Learning discrete adaptive receptive fields for graph convolutional networks," *Sci. China Inf. Sci.*, vol. 66, 2023, arXiv:2102.04634.
- **[7] X. Ma, J. Wang, H. Chen, and G. Song,** "Improving graph neural networks with structural adaptive receptive fields," in *Proc. Web Conf. (WWW)*, 2021, pp. 3432–3442.
- **[8] H. Yan, G. Ai, and X. Li,** "Selective-Hop Graph Neural Networks for semi-supervised node classification," *Neurocomputing*, vol. 616, p. 128812, 2025.
- **[9] H. Gao, F. Yang, Y. Yang, Y. Xu, and Y. Su,** "Adaptive receptive field graph neural networks," *Neural Netw.*, vol. 190, p. 107658, 2025.
