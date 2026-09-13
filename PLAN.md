# Phase 3A — Robustness, ACE Threshold Repair & Multi-Seed Benchmarking Plan

## 1. Overview & Research Objective

Phase 3A addresses three key requirements prior to final paper synthesis:
1. **ACE Threshold Repair & Verification**: Resolves the floating-point boundary truncation issue ($C(v) \approx 0.9299999999999999 < 0.9300$) in `src/ace/temporal_adaptive_context_corrected.py` by adding a numerical tolerance boundary ($\text{tol} = 10^{-6}$).
2. **Multi-Seed Robustness Experiment (5 Seeds $\times$ 9 Configurations)**: Trains and evaluates 9 core GNN configurations across 5 fixed random seeds (`42`, `123`, `456`, `789`, `2024`) under the strict temporal split protocol, computing mean $\pm$ standard deviation across all detection and latency metrics.
3. **Matched-Distribution Random-Routing Ablation Design**: Formally specifies the control experiment comparing ACE structural routing against random hop assignment matched to ACE's hop probability distribution.

---

## 2. Experiment Matrix (9 Model Configurations $\times$ 5 Seeds = 45 Checkpoints)

| Model Family | Context Strategy | Target Checkpoints (per seed $s \in \{42, 123, 456, 789, 2024\}$) |
| :--- | :--- | :--- |
| **GCN** | Fixed-1-Hop | `results/models/phase3a/gcn_fixed_1hop_seed{s}.pt` |
| **GCN** | Fixed-3-Hop | `results/models/phase3a/gcn_fixed_3hop_seed{s}.pt` |
| **GCN** | ACE Adaptive | `results/models/phase3a/gcn_ace_seed{s}.pt` |
| **GraphSAGE** | Fixed-1-Hop | `results/models/phase3a/sage_fixed_1hop_seed{s}.pt` |
| **GraphSAGE** | Fixed-3-Hop | `results/models/phase3a/sage_fixed_3hop_seed{s}.pt` |
| **GraphSAGE** | ACE Adaptive | `results/models/phase3a/sage_ace_seed{s}.pt` |
| **GAT** | Fixed-1-Hop | `results/models/phase3a/gat_fixed_1hop_seed{s}.pt` |
| **GAT** | Fixed-3-Hop | `results/models/phase3a/gat_fixed_3hop_seed{s}.pt` |
| **GAT** | ACE Adaptive | `results/models/phase3a/gat_ace_seed{s}.pt` |

---

## 3. Strict Temporal Protocol & Leakage Controls

- **Temporal Split**:
  - **Train**: Timestamps 1–34 (29,894 transactions)
  - **Validation**: Timestamps 35–40 (6,697 transactions)
  - **Test**: Timestamps 41–49 (9,973 labelled transactions)
- **Zero Lookahead Guarantee**: For any target node $v$ at time $t$, no node/edge with time step $> t$ is included in context extraction or graph building.
- **Validation-Only Selection**: Model checkpoints are selected strictly based on peak validation ROC-AUC on Timestamps 35–40. Test data is evaluated ONCE after checkpoint selection.

---

## 4. Files to Modify / Create

1. **`src/ace/temporal_adaptive_context_corrected.py`**:
   - Add numerical tolerance $\text{tol} = 10^{-6}$ to `select_hops_threshold`.
2. **`src/evaluation/run_phase3a_multiseed.py`** [NEW]:
   - Multi-seed execution pipeline to train 45 checkpoints and evaluate on test set.
3. **`PLAN.md`**:
   - Updated documentation for Phase 3A.

---

## 5. Output Artifact Directories

- Checkpoints: `results/models/phase3a/`
- Summary & Metrics:
  - `results/phase3a/multiseed_metrics.csv`
  - `results/phase3a/multiseed_summary.json`

---

## 6. Acceptance Criteria

1. ACE threshold fix restores 3-hop routing on test transactions under numerical tolerance without altering Formulation C.
2. All 45 checkpoints trained and persisted in `results/models/phase3a/`.
3. Complete mean $\pm$ std reporting produced across all 5 seeds for all 9 configurations.
4. Matched-distribution random-routing ablation design documented.
5. Phase 1 and Phase 2 result directories remain untouched.
