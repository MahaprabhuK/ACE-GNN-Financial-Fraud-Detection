# Phase 0 audit: focused experiments (budget sweep, depth-matched layers, latency)

Date: 2026-10-11. Read-only. No code or results were changed.

## 1. What was read

- `results/final/STATE_OF_TRUTH.md` (audit dated 2026-10-07)
- `results/final/per_seed_master.csv`, `paired_tests.*` (as summarised in STATE_OF_TRUTH sections 2 and 4)
- `results/v2/` E0/E2 reports and CSVs, `results/v2/cv/` (CV and the confirmation run from 2026-10-11)
- Router and extraction: `src/ace/temporal_adaptive_context_corrected.py`, `src/graph/temporal_graph.py`,
  `src/evaluation/run_phase3a_multiseed.py` (`load_data`, `extract_fixed_temporal_subgraph`)
- Random-Matched: `src/evaluation/run_v2_e2.py` (`get_hop`, `dhf_sha256`)
- Model: `src/models/classifier_models.py`
- Training: `src/evaluation/run_v2_ace_cv.py` (current fast pipeline), `src/evaluation/cv_build_union.py`
- Dashboard: `src/dashboard/app.py`, `src/dashboard/pages/*.py`

## 2. Results in `results/final/` predate the checkpoint fix

`results/v2/checkpoint_bug_demo.txt` shows that the earlier training scripts stored `model.state_dict()`
without `copy.deepcopy`, so the "best" checkpoint was really the last epoch. `per_seed_master.csv`,
`paired_tests.*` and the latency CSVs in `results/final/` were produced by those scripts. Their PR-AUC values
(e.g. GraphSAGE ACE 0.398, Random-matched 0.438, n=5) are therefore not comparable with the corrected
pipeline (E2, 20 seeds: ACE 0.4654 ± 0.0383, Random-matched 0.4589 ± 0.0457, MLP 0.4737 ± 0.0274).
**The new experiments should only be compared with corrected-protocol runs (`results/v2/`).**

## 3. Canonical ACE version: NOT settled → question for the user

| Where | Formula | Thresholds |
|---|---|---|
| `STATE_OF_TRUTH.md` §3, `per_seed_master.csv`, Phase 3A/3B | (a) C = 0.70(1−x_deg) + 0.30(1−x_dens) | T1 = 0.86, T2 = 0.93 |
| Paper drafts of 2026-10-08 (`ACE_GNN_CostFree_Routing_Revision.*`, `paper/merged_ace_degonly_full.tex`) | (b) C = 1 − min(deg/10, 1) | T1 = 0.80, T2 = 0.90 |
| All corrected-protocol work, 2026-10-09 to 10-11 (`run_v2_e2.py`, `cv_build_union.py`, current paper) | (a) | 0.86 / 0.93 |

STATE_OF_TRUTH only records which thresholds (a) used. It does not say which version is canonical, and (b)
was introduced after it was written. Per the prompt, I stopped here.

Technical point relevant to the choice: under (b) the score takes only 11 distinct values (deg = 0..10+),
so training-percentile thresholds cannot hit arbitrary budgets. The Phase 1 budget knob would move in
coarse jumps and ties would have to be broken somehow. Under (a) the density term makes C(v) nearly continuous.

## 4. Facts confirmed from code

| Item | Finding | Code |
|---|---|---|
| Degree | `graph.degree(v)` on a `networkx.DiGraph` = in + out (total, i.e. undirected count). Computed on the **full** graph, not the temporally filtered one. | `temporal_adaptive_context_corrected.py:68` |
| Temporal filter before scoring | Degree: **no**. Density: yes (uses `get_temporal_neighbors`, time_step ≤ t). In practice this changes nothing on Elliptic: 100% of edges join nodes in the same time step (`results/project/temporal_causality_audit.csv`), so no neighbour is ever from a later step. Within-step order is not available, so "causal" holds only at time-step granularity. | same file, l.71 |
| Density | `nx.density` of the undirected induced subgraph on the temporal 1-hop neighbours (target excluded); 0 if fewer than 2 neighbours. | l.71-75 |
| Hop expansion | BFS over successors ∪ predecessors (undirected), filtered to time_step ≤ target's. | `temporal_graph.py:15-60` |
| Top-10 truncation | All h-hop neighbours ranked by **global total degree**, top 10 kept, plus the target. Not hop-faithful: in 3-hop contexts high-degree far nodes can displace 1-hop neighbours (earlier audit: 25.5% target isolation). Induced subgraph keeps original edge directions. | `run_phase3a_multiseed.py:104-110` |
| Target classification | Node-level output of the GNN at `central_index` inside its own context subgraph (PyG increments `central_index` when batching). | `run_v2_ace_cv.py:Union.gather`, `run_v2_e2.py:run_seed` |
| Message direction | Edges stay directed (u→v). PyG passes messages source→target, so the target only receives from in-neighbours, even though the context was collected undirected. | `classifier_models.py`, `cv_build_union.py` |
| GNN layers | GraphSAGE: **2** `SAGEConv` layers (165→64→2), ReLU, dropout 0.5. With 2 layers, 3-hop nodes cannot reach the target (earlier test: max logit difference 1.9e-6). | `classifier_models.py:30-41` |
| Checkpoint selection | Best **validation ROC-AUC** (t = 35-40), `copy.deepcopy` of the state. Test is only predicted after selection. Validation only: OK. Note: PLAN v3 said validation PR-AUC; the current pipeline uses ROC-AUC. | `run_v2_ace_cv.py:train_eval` |
| Training | Adam lr 0.01, wd 5e-4, batch 256, 100 epochs, class weights n/(2·n_c), deterministic CUDA. | same |

## 5. Random-Matched as built

- Hop = f(SHA-256(txId)): 1 if h < 0.2561, 2 if h < 0.5757, else 3. Proportions are ACE's **test-split**
  proportions (25.6 / 32.0 / 42.4%). Over all labelled nodes ACE is 26.1 / 34.1 / 39.8%, so on train the
  random arm is slightly deeper than ACE.
- The assignment **does not depend on the seed**: every seed uses the same random routing. Only model init
  and batch order vary. This differs from the prompt ("fixed RNG per seed").
- It matches hop **proportions**, not cost. Actual mean context nodes on test: ACE 8.25, Random-matched 7.86,
  Fixed-1 3.34, Fixed-3 10.08 (ACE hop-1 nodes are hubs whose 1-hop context is already 5.97 nodes).
- Proposed for Phase 1: draw the random hops per seed (`np.random.default_rng(seed)`), matched to ACE's
  proportions **on each split separately**, and report actual avg nodes so cost differences are visible.

## 6. Statistical power: a problem for the planned design

In E2 (20 seeds, corrected protocol), ACE − Random-matched = +0.0066 PR-AUC, 95% CI [−0.027, +0.040].
This implies an SD of the paired difference of ≈ 0.07, because each strategy trains a separate model.
Smallest difference detectable with 80% power at α = 0.05, before Holm:

| seeds | detectable Δ (≈ 2.8·SD/√n) |
|---|---|
| 5 | ≈ 0.09 |
| 10 | ≈ 0.06 |
| 20 | ≈ 0.045 |

After Holm across 8 budgets the threshold is higher still. With 5 seeds the sweep will almost certainly
show "no significant difference" at every budget whatever the truth, so a null result would be uninformative.

## 7. Runtime estimate (RTX 3050 6 GB)

Measured per training run on the paper split with the fast union pipeline: 60-150 s (≈ 100 s average;
Random-matched runs are slower, 140-200 s). Building contexts: per-node selection from cached 1/2/3-hop
contexts takes a few minutes per arm. Fixed-2 needs one union build (≈ 10 min).

| Phase | Runs per seed | 5 seeds | 10 seeds |
|---|---|---|---|
| 1: 8 budgets × {ACE, Random, Inverse} + 3 anchors | 27 | ≈ 3.8 h | ≈ 7.5 h |
| 2: depth-matched (1L/1h, 2L/2h, 3L/3h, 3L/ACE; 2L/3h reused) | 4 | ≈ 0.6 h | ≈ 1.2 h |
| 3: latency benchmark | n/a | ≈ 0.3 h | ≈ 0.3 h |
| Context building | n/a | ≈ 0.5 h | ≈ 0.5 h |
| **Total** | | **≈ 5 h** | **≈ 9.5 h** |

Both exceed the ~4 h line in the prompt, so its rule gives **5 seeds**. Given section 6, 5 seeds are too
few for a meaningful test. Alternative: 6 budgets + anchors at 10 seeds ≈ 7 h total.

## 8. Other blockers found

- **No LaTeX compiler installed** (no pdflatex/latexmk/tectonic/MiKTeX). `paper/ACE_Cascade_IEEE.pdf` appears
  to come from the .docx route (`src/paper/build_ieee_docx.py`). Phase 5's "compile the LaTeX" needs MiKTeX
  or TeX Live installed.
- **No .bib file.** `paper/final_ieee_submission.tex` uses 17 inline `\bibitem`s. `paper/draft.md` exists.
- **Paper scope conflict.** `paper/final_ieee_submission.tex` (edited 2026-10-11 12:36, uncommitted) is now
  a *cascade* paper ("Escalate Only When Suspicious: Adaptive Context **Escalation**"). Its confirmed result
  is cascade > MLP; it already reports that ACE routing ≈ random depth assignment. The new prompt refocuses
  the paper on routing vs Random-Matched. These are different papers.
- **Method name**: the repo uses Expansion, Extraction and, since today, Escalation.
- `pyvis` is not installed (plotly 6.9 and streamlit 1.60 are). Page 1 can use plotly instead.
- The dashboard `app.py` loads a hero image from a hard-coded path in another tool's cache directory
  (`C:/Users/.../.gemini/antigravity-ide/...`). It is guarded by `exists()`, so this is harmless.
