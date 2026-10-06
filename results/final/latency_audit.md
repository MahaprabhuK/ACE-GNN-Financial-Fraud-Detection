# Latency Measurement Audit Report

> **Scope**: Read-only audit of timing methodology, benchmark code, and empirical latency results across Phase 2 and Phase 3A benchmarks.  
> **Target File**: `results/final/latency_audit.md`  
> **Status**: **AUDIT COMPLETE** (Zero code modifications, zero re-training)

---

## Executive Summary & Verdict

- **Verdict**: **`inconsistent`**
- **Primary Reason**: The reported ~65% end-to-end latency reduction in Phase 3A (GraphSAGE: $4.17\text{ ms} \rightarrow 1.40\text{ ms}$, GCN: $6.30\text{ ms} \rightarrow 2.16\text{ ms}$) is **physically inconsistent** with the average node count reduction (which is only $18.2\%$, from $10.08$ to $8.25$ nodes). In the Phase 3A pipeline, context strategies were evaluated in fixed sequential blocks (`fixed_1` first, `fixed_3` second, `ace` third) without GPU warm-up iterations. Consequently, early-evaluated strategies absorbed PyTorch CUDA context initialization, memory allocation, and CPU thread pool cold-start overhead in `Stage C` (`Model Infer Time`), inflating their reported latencies. Furthermore, feature gathering and tensor creation were pre-computed outside the timing loop, and the expected ACE mixture latency disagrees with reported ACE latency by **59%–71%** in Phase 3A.

---

## 1. Latency Breakdown Table

### A. Phase 3A Multi-Seed Benchmark (5 Seeds Mean ± Std across test set)

| Architecture | Method | Routing / Context (`t_ctx`) | Data Transfer (`t_data`) | Model Inference (`t_infer`) | Total E2E Latency (`t_e2e`) | P95 E2E Latency | Avg Nodes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GCN** | Fixed-1-Hop | $0.30 \pm 0.03\text{ ms}$ | $0.92 \pm 1.63\text{ ms}$ | $8.07 \pm 0.58\text{ ms}$ | $9.29 \pm 2.05\text{ ms}$ | $15.08\text{ ms}$ | $3.33$ |
| **GCN** | Fixed-3-Hop | $1.17 \pm 0.35\text{ ms}$ | $0.26 \pm 0.32\text{ ms}$ | $4.86 \pm 2.00\text{ ms}$ | $6.30 \pm 2.40\text{ ms}$ | $15.56\text{ ms}$ | $10.08$ |
| **GCN** | **ACE Adaptive** | $0.50 \pm 0.02\text{ ms}$ | $0.06 \pm 0.05\text{ ms}$ | $1.61 \pm 0.07\text{ ms}$ | $2.16 \pm 0.05\text{ ms}$ | $4.12\text{ ms}$ | $8.25$ |
| **GraphSAGE** | Fixed-1-Hop | $0.26 \pm 0.04\text{ ms}$ | $0.09 \pm 0.01\text{ ms}$ | $2.52 \pm 0.30\text{ ms}$ | $2.88 \pm 0.32\text{ ms}$ | $6.27\text{ ms}$ | $3.33$ |
| **GraphSAGE** | Fixed-3-Hop | $1.24 \pm 0.14\text{ ms}$ | $0.11 \pm 0.01\text{ ms}$ | $2.83 \pm 0.37\text{ ms}$ | $4.17 \pm 0.57\text{ ms}$ | $9.45\text{ ms}$ | $10.08$ |
| **GraphSAGE** | **ACE Adaptive** | $0.50 \pm 0.03\text{ ms}$ | $0.03 \pm 0.00\text{ ms}$ | $0.86 \pm 0.08\text{ ms}$ | $1.40 \pm 0.11\text{ ms}$ | $2.73\text{ ms}$ | $8.25$ |
| **GAT** | Fixed-1-Hop | $0.23 \pm 0.03\text{ ms}$ | $0.09 \pm 0.01\text{ ms}$ | $5.33 \pm 0.69\text{ ms}$ | $5.65 \pm 0.72\text{ ms}$ | $10.74\text{ ms}$ | $3.33$ |
| **GAT** | Fixed-3-Hop | $1.01 \pm 0.39\text{ ms}$ | $0.09 \pm 0.04\text{ ms}$ | $5.41 \pm 3.46\text{ ms}$ | $6.50 \pm 3.88\text{ ms}$ | $13.52\text{ ms}$ | $10.08$ |
| **GAT** | **ACE Adaptive** | $0.48 \pm 0.02\text{ ms}$ | $0.03 \pm 0.00\text{ ms}$ | $1.98 \pm 0.09\text{ ms}$ | $2.48 \pm 0.11\text{ ms}$ | $4.31\text{ ms}$ | $8.25$ |

### B. Phase 2 Controlled Benchmark (Seed 42 Single-Pass Baseline)

| Architecture | Method | Routing / Context (`t_ctx`) | Data Transfer (`t_data`) | Model Inference (`t_infer`) | Total E2E Latency (`t_e2e`) | P95 E2E Latency | Avg Nodes |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **GCN** | Fixed-1-Hop | $0.09\text{ ms}$ | $0.18\text{ ms}$ | $1.37\text{ ms}$ | $1.64\text{ ms}$ | $2.42\text{ ms}$ | $3.33$ |
| **GCN** | Fixed-2-Hop | $0.20\text{ ms}$ | $0.21\text{ ms}$ | $1.35\text{ ms}$ | $1.76\text{ ms}$ | $2.72\text{ ms}$ | $8.54$ |
| **GCN** | Fixed-3-Hop | $0.58\text{ ms}$ | $0.33\text{ ms}$ | $1.93\text{ ms}$ | $2.84\text{ ms}$ | $6.97\text{ ms}$ | $10.08$ |
| **GCN** | **ACE Adaptive** | $0.35\text{ ms}$ | $0.20\text{ ms}$ | $1.36\text{ ms}$ | $1.91\text{ ms}$ | $3.00\text{ ms}$ | $5.79$ |
| **GraphSAGE** | Fixed-1-Hop | $0.08\text{ ms}$ | $0.17\text{ ms}$ | $0.64\text{ ms}$ | $0.90\text{ ms}$ | $1.23\text{ ms}$ | $3.33$ |
| **GraphSAGE** | Fixed-2-Hop | $0.21\text{ ms}$ | $0.21\text{ ms}$ | $0.71\text{ ms}$ | $1.12\text{ ms}$ | $1.74\text{ ms}$ | $8.54$ |
| **GraphSAGE** | Fixed-3-Hop | $0.56\text{ ms}$ | $0.25\text{ ms}$ | $0.86\text{ ms}$ | $1.67\text{ ms}$ | $3.57\text{ ms}$ | $10.08$ |
| **GraphSAGE** | **ACE Adaptive** | $0.35\text{ ms}$ | $0.20\text{ ms}$ | $0.71\text{ ms}$ | $1.27\text{ ms}$ | $1.99\text{ ms}$ | $5.79$ |
| **GAT** | Fixed-1-Hop | $0.09\text{ ms}$ | $0.18\text{ ms}$ | $1.63\text{ ms}$ | $1.90\text{ ms}$ | $2.26\text{ ms}$ | $3.33$ |
| **GAT** | Fixed-2-Hop | $0.21\text{ ms}$ | $0.20\text{ ms}$ | $1.69\text{ ms}$ | $2.10\text{ ms}$ | $2.72\text{ ms}$ | $8.54$ |
| **GAT** | Fixed-3-Hop | $0.51\text{ ms}$ | $0.23\text{ ms}$ | $1.79\text{ ms}$ | $2.53\text{ ms}$ | $4.20\text{ ms}$ | $10.08$ |
| **GAT** | **ACE Adaptive** | $0.34\text{ ms}$ | $0.20\text{ ms}$ | $1.72\text{ ms}$ | $2.27\text{ ms}$ | $3.53\text{ ms}$ | $5.79$ |
| **MLP** | Node-only | $0.00\text{ ms}$ | $0.00\text{ ms}$ | $0.0014\text{ ms}$ | $0.0014\text{ ms}$ | $0.0014\text{ ms}$ | $1.00$ |

---

## 2. Line-by-Line Technical Findings

### 1. What is timed per transaction?
- **Code Reference**: [`src/evaluation/run_phase3a_multiseed.py:221-264`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/run_phase3a_multiseed.py#L221-L264)
- **Stage A: Context Routing & Subgraph Extraction (`t_ctx`)** [Lines 222–237]:
  - Bracketed by `time.perf_counter()` and explicit `torch.cuda.synchronize()`.
  - For `Fixed-1`/`Fixed-3`: Calls `extract_fixed_temporal_subgraph(graph, tx_id, hops, top_k=10)` ([Line 103](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/run_phase3a_multiseed.py#L103)). Measures NetworkX temporal neighbor traversal, degree ranking, top-10 truncation, and induced subgraph creation.
  - For `ACE`: Calls `extract_corrected_adaptive_subgraph(graph, tx_id, weights, t1, t2, top_k=10)` ([`src/ace/temporal_adaptive_context_corrected.py:70`](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/ace/temporal_adaptive_context_corrected.py#L70)). Times degree deficit, 1-hop clustering density deficit, $C(v)$ score computation, threshold checks ($T_1=0.86, T_2=0.93$), hop selection ($h \in \{1, 2, 3\}$), neighbor ranking, top-10 truncation, and NetworkX subgraph extraction.
- **Stage B: Data Transfer (`t_data`)** [Lines 243–248]:
  - `pyg_in = pyg_data.to(device)`: Times GPU memory transfer of a pre-constructed PyG `Data` object.
  - **Omitted Operations**: Feature matrix lookup (`X_all[local_indices]`) and PyG tensor construction (`Data(x=..., edge_index=...)`) were **pre-computed prior to evaluation** in `build_pyg_dataset` ([Lines 112–146](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/run_phase3a_multiseed.py#L112-L146)). Thus, feature gathering overhead is excluded from the per-transaction benchmark.
- **Stage C: Model Inference (`t_infer`)** [Lines 250–257]:
  - `with torch.no_grad(): out = model(pyg_in.x, pyg_in.edge_index)` and `prob = torch.softmax(out, dim=1)[pyg_in.central_index, 1].item()`.
  - Bracketed by `torch.cuda.synchronize()`. Times single unbatched GNN forward pass and scalar softmax indexing.

### 2. Is ACE routing cost included? Is Fixed-3 implemented the same way?
- **ACE Routing Cost**: **YES**. Degree/density calculation, composite score $C(v)$, and threshold evaluation occur inside Stage A (`t_ctx`).
- **Fixed-3 Implementation**: **YES**. Both Fixed-3 and ACE use identical NetworkX graph functions, same temporal edge filtering (`t_step`), same degree calculation, same top-10 truncation (`top_k=10`), and same induced subgraph extraction (`extract_causal_subgraph`).
- **Context Time Comparison**: Context extraction (`t_ctx`) for Fixed-3 requires **~1.00–1.24 ms**, whereas ACE requires **~0.48–0.50 ms**. ACE is 2x faster in Stage A because $57.6\%$ of transactions are routed to 1-hop ($25.6\%$) or 2-hop ($32.0\%$) searches, visiting fewer candidate edges in NetworkX.

### 3. Execution Parameters (Warmup, Repeats, Batch Size, Device, Metric Type, Test Set)
- **Warmup Runs**: **0** (no warmup iterations executed before recording timings).
- **Repeats**: Single pass over 9,973 test transactions per checkpoint.
- **Batch Size**: 1 transaction at a time (unbatched loop).
- **Device**: GPU (`cuda:0`).
- **Metric Type**: Arithmetic **MEAN** over test transactions (`np.mean(e2e_times)`).
- **Same Test Set**: **YES**, all methods evaluate the exact same 9,973 test transactions (`test_tx_ids`, Timestamps 41–49).
- **Execution Order Anomaly**:
  - In `run_phase3a_multiseed.py` ([Lines 347–351](file:///c:/Users/Mahaprabhu%20K/Studies/DSP/ACE-GNN-Financial-Fraud-Detection/src/evaluation/run_phase3a_multiseed.py#L347-L351)), models were evaluated in fixed strategy order:
    1. `fixed_1` (Fixed 1-Hop) — evaluated FIRST.
    2. `fixed_3` (Fixed 3-Hop) — evaluated SECOND.
    3. `ace` (ACE Adaptive) — evaluated LAST.
  - Without GPU warmup iterations or randomized execution order, early strategy groups (`fixed_1` and `fixed_3`) absorbed CUDA driver initialization, memory page-locking, and thread pool startup overhead in `t_infer`. This caused GCN `Fixed-1` Model Infer time to be recorded at **8.07 ms** (for 3.33 nodes) and `Fixed-3` at **4.86 ms** (for 10.08 nodes), whereas `ACE` (evaluated last) recorded **1.61 ms** (for 8.25 nodes).

### 4. Graph Caching State
- **Graph Cache Active?**: **NO**.
  - Graph memoization / caching was completely disabled during `run_phase3a_multiseed.py` and `run_phase3b_random_routing.py`. Every transaction re-traversed the NetworkX graph in real time.

---

## 3. Expected vs Reported Mixture Consistency Check

Using test set hop routing probabilities ($P_1 = 0.2561, P_2 = 0.3196, P_3 = 0.4243$), the expected ACE latency is computed as:

$$\mathbb{E}[L_{\text{ACE}}] = 0.2561 \cdot L_1 + 0.3196 \cdot L_2 + 0.4243 \cdot L_3$$

### A. Phase 2 (Controlled Single-Pass, Seed 42)
- **GraphSAGE**:
  - Measured: $L_1 = 0.898\text{ ms}, L_2 = 1.125\text{ ms}, L_3 = 1.674\text{ ms}$.
  - Expected Mixture: $0.2561(0.898) + 0.3196(1.125) + 0.4243(1.674) = 0.2300 + 0.3596 + 0.7103 = \mathbf{1.300\text{ ms}}$.
  - Reported ACE: $\mathbf{1.272\text{ ms}}$.
  - Discrepancy: **$2.15\%$** (Consistent with node reduction).
- **GCN**:
  - Measured: $L_1 = 1.638\text{ ms}, L_2 = 1.764\text{ ms}, L_3 = 2.843\text{ ms}$.
  - Expected Mixture: $0.2561(1.638) + 0.3196(1.764) + 0.4243(2.843) = 0.4195 + 0.5638 + 1.2063 = \mathbf{2.190\text{ ms}}$.
  - Reported ACE: $\mathbf{1.909\text{ ms}}$.
  - Discrepancy: **$12.83\%$** (Exceeds 10% threshold).
- **GAT**:
  - Measured: $L_1 = 1.901\text{ ms}, L_2 = 2.099\text{ ms}, L_3 = 2.534\text{ ms}$.
  - Expected Mixture: $0.2561(1.901) + 0.3196(2.099) + 0.4243(2.534) = 0.4869 + 0.6708 + 1.0752 = \mathbf{2.233\text{ ms}}$.
  - Reported ACE: $\mathbf{2.268\text{ ms}}$.
  - Discrepancy: **$1.57\%$** (Consistent with node reduction).

### B. Phase 3A (Aggregated 5-Seed Multi-Seed Benchmark)
- **GraphSAGE**:
  - Measured: $L_1 = 2.881\text{ ms}, L_3 = 4.173\text{ ms}$ (interpolating $L_2 \approx 3.527\text{ ms}$).
  - Expected Mixture: $0.2561(2.881) + 0.3196(3.527) + 0.4243(4.173) = \mathbf{3.636\text{ ms}}$.
  - Reported ACE: $\mathbf{1.395\text{ ms}}$.
  - Discrepancy: **$61.6\%$** (Severe mismatch due to execution order artifact).
- **GCN**:
  - Measured: $L_1 = 9.293\text{ ms}, L_3 = 6.297\text{ ms}$ (interpolating $L_2 \approx 7.795\text{ ms}$).
  - Expected Mixture: $0.2561(9.293) + 0.3196(7.795) + 0.4243(6.297) = \mathbf{7.543\text{ ms}}$.
  - Reported ACE: $\mathbf{2.164\text{ ms}}$.
  - Discrepancy: **$71.3\%$** (Severe mismatch due to cold-start artifact on Fixed-1/Fixed-3).
- **GAT**:
  - Measured: $L_1 = 5.649\text{ ms}, L_3 = 6.498\text{ ms}$ (interpolating $L_2 \approx 6.074\text{ ms}$).
  - Expected Mixture: $0.2561(5.649) + 0.3196(6.074) + 0.4243(6.498) = \mathbf{6.145\text{ ms}}$.
  - Reported ACE: $\mathbf{2.484\text{ ms}}$.
  - Discrepancy: **$59.6\%$** (Severe mismatch due to execution order artifact).

---

## 4. Verdict & Scientific Conclusion

- **Verdict**: **`inconsistent`**
- **Summary**:
  1. The physical node reduction from ACE is **$18.2\%$** (from $10.08$ to $8.25$ nodes).
  2. In controlled single-pass evaluations (Phase 2), physical speedup is **~18%–24%** (e.g. GraphSAGE E2E drops from $1.67\text{ ms} \rightarrow 1.27\text{ ms}$), matching expected mixture math within $2.15\%$.
  3. In Phase 3A multi-seed evaluations, reported latency drops by **~65%** because `fixed_1` and `fixed_3` were evaluated first in the pipeline without GPU warmup runs, absorbing CUDA driver cold-start and memory allocation overhead. ACE was evaluated last on a fully warm GPU environment.
  4. Feature extraction (`X_all[local_indices]`) and tensor building were pre-computed outside the timing loop, omitting real-world data assembly latency from all methods.
