# ACE-GNN Project — Critical Faculty-Style Evaluation
**Prepared for review before 31 August 2026**
**Basis:** Provided codebase summary only. No source files were reviewed. All claims about "what is implemented" are inferred strictly from the summary text.

---

## 1. Project Understanding (from summary only)

| Component | Status | Notes |
|---|---|---|
| Problem | Implemented | Binary fraud/illicit-transaction classification on a transaction graph |
| Dataset | Implemented | Elliptic Bitcoin Dataset (203,769 nodes, 234,355 edges, 49 time steps) |
| Graph construction | Implemented | Directed money-flow graph; standard Elliptic format |
| Preprocessing | Cannot be determined | No mention of feature normalization, train/test temporal split, class-imbalance handling |
| ACE mechanism | Implemented | Logistic-regression-weighted complexity score → routes to 1/2/3-hop extraction |
| Top-k subgraph extraction | Implemented | Default k=10, highest-degree induced subgraph |
| Graph caching | Implemented | In-memory `GraphCache`, avoids redundant extraction |
| GNN architecture | Implemented | 2-layer GCNConv, 165→64→2, ReLU, dropout 0.5 |
| Training process | Partially implemented | A trained checkpoint (`baseline_gcn.pt`) exists; hyperparameters, epochs, loss function, seed, split strategy — cannot be determined |
| Inference process | Implemented | `predictor.py` loads model + graph, serves single-transaction predictions |
| Fraud detection process | Implemented | Standard 2-class softmax classification |
| Streaming/simulation | Implemented | `TransactionStream`, `LiveStreamFeed`, replays historical time steps or simulates live |
| Investigation/chain tracing | Implemented | Upstream root-finding + downstream beam search |
| Evaluation methodology | Partially implemented | ROC-AUC/PR-AUC/F1 reported for baseline; masking experiment reported; ablation isolating ACE — cannot be determined |
| Baselines | Partially implemented | Gradient Boosting is mentioned as a comparator; no mention of MLP, Random Forest, LR, or GAT/GraphSAGE baselines |
| Existing results | Partially implemented | Two result sets only: clean-data baseline GCN metrics, and one masking comparison point (50%) |
| Dashboard | Implemented | 5-page Streamlit app: live monitor, chain investigation, verification workflow, feature X-ray, model bake-off |
| Indian IFSC/identity/INR mapping | Implemented | Deterministic SHA-256-based mapping of anonymous nodes to synthetic Indian bank identities |

**Important gap:** The summary states the **deployed** model is `baseline_gcn.pt`, described as a model selected because *"full-graph message passing captures wider structural context"* — i.e., it appears to be trained/run on the **full graph**, not on ACE-extracted subgraphs. This is the single most important issue in the whole project and is addressed in Section 3.

---

## 2. Criterion 1 — Innovation Audit

### Component-by-component novelty classification

| # | Component | Classification | Basis |
|---|---|---|---|
| 1 | Adaptive hop selection based on structural complexity | Known technique applied in a new context | Adaptive/dynamic receptive-field selection is an established GNN research line (GeniePath/AAAI 2019, GRARF, STAR-GNN/WWW 2021, Selective-Hop GNNs, ADRP-GNN 2025). Your discrete 1/2/3-hop rule-based router is a simplified, non-learned instance of this idea. |
| 2 | Logistic-regression-calibrated complexity weighting | Engineering contribution | A hand-fit/regression-fit 3-feature linear scoring rule is a lightweight heuristic, not a novel learning method. Fine as engineering, not as a methodological claim. |
| 3 | 1/2/3-hop discretized routing | Established technique | Threshold-based, non-learned hop selection is simpler than published adaptive-hop methods, most of which learn the policy (RL, attention, meta-learner). |
| 4 | Top-k induced subgraph extraction | Established technique | Degree-based subgraph sampling is standard graph ML practice. |
| 5 | Graph caching for repeated extraction | Engineering contribution | Memoization of repeated subgraph queries. Sound systems engineering; not a research contribution. |
| 6 | Combining adaptive context extraction + GCN | Known technique applied in a new context | The *combination*, specifically for the Elliptic dataset with this exact heuristic, could be argued as an application-level contribution — but only if ACE is shown to change results (see Section 3). |
| 7 | Feature-masking robustness evaluation | Known technique applied in a new context | Feature-masking/missing-feature robustness for GNNs is an established evaluation protocol (Zhao & Akoglu 2020's missing-feature setting; GCNmf; Feature Propagation, OpenReview 2021/2022). Applying it to Elliptic + comparing against Gradient Boosting is a reasonable **experimental design choice**, not a new method. |
| 8 | Real-time transaction-stream simulation | Engineering contribution | Standard producer/consumer queue simulation over historical time steps. |
| 9 | Money-flow beam-search investigation | Engineering contribution | Beam search for path reconstruction is a classical search technique repurposed for investigation UX. |
| 10 | Indian IFSC/identity/INR mapping | Engineering contribution / visualization layer | This is a deterministic hash-based data transformation for presentation purposes, not a modeling or algorithmic contribution. |

### A. What can legitimately be claimed as the research contribution?
The **minimum defensible claim** is: *"An engineered, rule-based adaptive-context-extraction front end for GCN-based fraud detection on the Elliptic dataset, evaluated for its effect on inference cost (via caching and adaptive hop depth) and on robustness to missing features, compared against a full-graph GCN and a tabular Gradient Boosting baseline."* This is an **applied systems/evaluation contribution**, not a new algorithm. It is only defensible if the isolating experiment in Section 3 is actually run and ACE is shown to matter.

### B. What is NOT innovation
Explicitly non-novel / non-research components: the entire Streamlit dashboard (5 pages), the PyVis network visualization, the India map, the verification workflow (Approve/Flag/Dismiss), the dossier export (Markdown/JSON/HTML), the synthetic IFSC/INR identity mapping, the live-stream simulator, and the beam-search chain tracer. These are legitimate **engineering/software artifacts** that make the system demonstrable, but none of them are research contributions and should not be framed as such in the paper's "Proposed Methodology" or "Contribution" sections. They belong in an "Implementation" or "System" section, clearly separated from the "Methodology"/"Contribution" section.

### C. Research gap (one paragraph)
Deployed GNN-based fraud-detection systems commonly either process the full transaction graph (expensive, doesn't scale to real-time streaming) or a fixed-size neighborhood around each node (cheap but loses structural context for topologically complex transactions). This project addresses the applied problem of selecting per-transaction context depth cheaply, using an interpretable, low-cost structural heuristic (degree, density, temporal recency) rather than a learned policy, evaluated specifically under two operationally relevant conditions for financial-crime investigation: streaming/real-time throughput (via caching) and adversarial feature incompleteness (via masking), on the public Elliptic benchmark.

### D. Innovation strength: **3/10**
Rationale: Every individual algorithmic component (adaptive hop selection, subgraph extraction, caching, GCN on Elliptic, feature-masking robustness) is established in the literature, several going back to 2019–2021, some very recent (2025–2026) confirming the space is still active but crowded. The engineering integration (dashboard, Indian identity mapping, investigation tooling) is real and non-trivial effort but is explicitly excluded from "innovation" by course criteria that separate research contribution from implementation. The one potentially interesting empirical claim — ACE's independent effect on performance/cost — is **not currently demonstrated** by the reported results (see Section 3), which is what would have justified a higher score.

### E. Verdict: **BORDERLINE — leaning NO** unless the isolating experiment (Section 3) and at least 2 of the modifications below are completed.

### F. Realistic modifications before 31 August 2026

1. **Modification:** Run the four-way ablation (Full-graph GCN vs Fixed-1-hop GCN vs Fixed-3-hop GCN vs ACE-adaptive GCN), all with identical training regime.
   **Why it improves novelty:** Converts the paper from "we built a system" to "we measured whether adaptive context helps," which is the actual scientific question implied by the project name.
   **Implementation idea:** Reuse existing `ace_pipeline.py`/`gnn_model.py`; add two fixed-hop configurations by hardcoding hop count in the ACE router.
   **Experiment required:** ROC-AUC/PR-AUC/F1 + inference time + nodes processed per config, on the same test split.
   **Feasibility:** High — no new modeling code, only configuration and re-running existing pipeline 3–4 times.

2. **Modification:** Report cache hit/miss rate and latency reduction from `GraphCache` under the streaming simulator.
   **Why it improves novelty:** Turns "we added a cache" (engineering) into "we measured a systems tradeoff" (a legitimate applied-systems result).
   **Implementation idea:** Instrument `GraphCache` with counters; run `LiveStreamFeed` for N transactions with cache on/off.
   **Experiment required:** Hit rate, average latency with/without cache, memory footprint.
   **Feasibility:** High — instrumentation only, hours of work.

3. **Modification:** Add one more baseline: a fixed-hop or full-graph GCN under feature masking, alongside Gradient Boosting, so the "33% slower degradation" claim compares like-for-like architectures, not just GNN-vs-tabular.
   **Why it improves novelty:** Currently the masking result could be entirely due to "GNN vs tabular" rather than "ACE vs no-ACE," conflating two different comparisons.
   **Implementation idea:** Extend the existing masking evaluation script to sweep the same 0/25/50/75% masking levels across all models already implemented (full-graph GCN, ACE-GNN, Gradient Boosting).
   **Experiment required:** ROC-AUC at 0/25/50/75% masking for each model; plot degradation curves.
   **Feasibility:** High — extends existing evaluation harness, no new architecture.

4. **Modification:** State and justify the "33% slower degradation" formula explicitly (see Section 5), and report it at more than one masking level.
   **Why it improves novelty:** A single-point comparison at 50% masking is not a "degradation rate"; faculty will ask for the actual formula and multiple points.
   **Implementation idea:** Compute AUC at 0/25/50/75/100% masking for both models, fit or compute slope of AUC drop vs masking level, compare slopes.
   **Experiment required:** Full masking sweep, not one point.
   **Feasibility:** High — same script as (3), different framing.

5. **Modification (optional, higher effort):** Replace the hand-set logistic-regression weights with weights fit on a labeled validation subset with a stated objective (e.g., minimizing FLOPs subject to an AUC-drop constraint), and report what the calibration data and criterion were.
   **Why it improves novelty:** Currently "0.7665/0.2237/0.0098" reads as an unexplained magic constant; grounding it in an explicit calibration procedure is a small but real methodological addition.
   **Implementation idea:** Document (or, if not yet done, actually run) a grid/regression search over hop assignment vs a cost-accuracy tradeoff objective.
   **Experiment required:** Show the calibration curve/procedure that produced these three coefficients.
   **Feasibility:** Medium — depends on whether this was already done; if the coefficients were arbitrarily chosen, this needs real work before 31 Aug and may not be feasible in the remaining time.

---

## 3. Critical ACE-GNN Question — Where does ACE contribute?

**Direct answer: as described, the current results do not demonstrate that ACE improves fraud detection. They demonstrate that a standard full-graph GCN performs well on Elliptic — a well-replicated result in the literature (published GCN results on Elliptic report ROC-AUC around 0.95, consistent with your 0.958).**

Reasoning:
- The summary states the *baseline* GCN (`baseline_gcn.pt`) was **selected for deployment** over the subgraph-trained (presumably ACE-based) GCN, explicitly because full-graph message passing gave wider context.
- This means the headline 0.9580 ROC-AUC / 0.9552 PR-AUC / 0.8887 F1 numbers describe the **full-graph model**, not the ACE pipeline.
- ACE's stated purpose is to reduce computational cost by adaptively limiting context, but no efficiency-vs-accuracy tradeoff numbers (nodes processed, inference time, memory) are given comparing ACE-restricted inference against full-graph inference.
- The one place ACE-GNN appears in the *results* is the masking experiment (0.8860 ROC-AUC at 50% masking), but there is no matching "full-graph GCN under masking" or "fixed-hop GCN under masking" number to isolate whether ACE's adaptive routing, versus simply being a GNN at all, causes the robustness advantage over Gradient Boosting.

**Conclusion:** as it stands, the results primarily demonstrate "GCNs work on Elliptic" (a well-known, not-novel finding) and "GNNs beat tabular models when features are masked" (also a known finding — see Section 6). They do **not** currently isolate or demonstrate ACE's own contribution to either accuracy or efficiency.

### Minimum experiment needed
A controlled 4-way (or at minimum 3-way) comparison, same train/test split, same model capacity where possible:

| Config | Purpose |
|---|---|
| Full-graph GCN | Upper bound on context, current deployed baseline |
| Fixed-hop GCN (e.g., always 2-hop) | Isolates "does adaptivity matter" vs "does any local subgraph work" |
| ACE-GNN (adaptive hop, no cache) | The actual proposed method |
| ACE-GNN + Cache | Adds the systems-efficiency claim |

Measured per config:
- ROC-AUC, PR-AUC, F1 (accuracy side)
- Inference time per transaction, total nodes processed (efficiency side)
- Cache hit rate / miss rate, memory usage (for the +Cache row only)

This is the single most important addition to make before the review — without it, "ACE-GNN" is a name attached to a system whose deployed accuracy numbers come from a component (full-graph GCN) that does not use ACE at all.

---

## 4. Dataset & Indian Banking Mapping — How to describe it academically

This must be described precisely to avoid an integrity problem in the paper and viva.

**What it is:** A **synthetic post-hoc visualization/identity layer**. Concretely: real Elliptic Bitcoin transaction graph + model predictions, deterministically (SHA-256-based) mapped onto a real, public list of Indian bank branch locations (IFSC codes) and **synthetically generated** customer names, account numbers, and currency-converted amounts.

**What it is NOT:**
- **Not** real Indian banking transaction data.
- **Not** a dataset the model was trained or evaluated on — the model is trained/evaluated purely on Elliptic Bitcoin data. IFSC/INR mapping happens only in the presentation layer, after inference.
- **Not** a "synthetic banking dataset" in the sense of a generative simulation model of banking behavior — it is a deterministic relabeling/renaming of already-existing (Bitcoin) transaction records for illustrative geographic/currency context.

**Correct academic phrasing to use in the paper:** *"For demonstration purposes, we deterministically map anonymized Elliptic transaction records onto publicly available Indian bank branch (IFSC) metadata and synthetically generated cardholder identities and INR-converted amounts, to illustrate how the system would present findings to an investigator in an Indian banking context. This mapping is a visualization/UX layer only; all model training and evaluation was performed exclusively on the Elliptic Bitcoin Dataset."*

**Viva answer if asked "is this real Indian banking data?":** "No — it is a real, public Elliptic dataset relabeled with real IFSC branch metadata and synthetic customer identities for illustration. No real Indian customer or transaction data is used anywhere in the system."

Any wording implying the model was "evaluated on Indian banking data" or "detects fraud in Indian banks" would be an overclaim that a faculty member is very likely to catch and penalize.

---

## 5. Results Audit

**Are the metrics sufficient?** No. ROC-AUC/PR-AUC/F1 for one model configuration, plus a single masking data point, is not enough to support the project's stated contribution (ACE). Missing: precision, recall, confusion matrix at a chosen threshold, and critically, all the ablation metrics from Section 3.

**Are the baselines appropriate?** Partially. Gradient Boosting is a reasonable tabular baseline (matches literature practice, e.g., original Weber et al. Elliptic paper used Random Forest). But no baseline isolates ACE's contribution (no fixed-hop GCN, no full-graph-under-masking).

**Are the comparisons fair?** Not fully — comparing "ACE-GNN" to "Gradient Boosting" conflates two independent variables: (a) graph vs tabular model class, and (b) adaptive vs fixed context. A faculty member will ask you to separate these.

**Is the masking experiment scientifically meaningful?** The general design (compare degradation of a graph model vs tabular model as features are masked) is meaningful and matches an established evaluation protocol in the literature. But a single 50%-masking point is thin; a sweep (0/25/50/75/100%) is needed to make a "degrades slower" claim credible.

**Is "33% slower degradation" correctly defined?** As stated in the summary, **no formula is given**, so this cannot currently be verified or defended. You must define and report it explicitly, e.g.:

```
DegradationRate(model) = (AUC_clean − AUC_masked) / AUC_clean
RelativeDifference = (DegradationRate(GB) − DegradationRate(ACE-GNN)) / DegradationRate(GB)
```

Only once this formula is stated and computed from actual clean-vs-masked AUC values for both models can "33% slower" be defended in a viva. If this number was computed differently (or not computed at all yet), it must be recalculated and the formula shown in the paper — do not present a percentage without its defining formula.

**Missing ablations:**
- ACE vs fixed-hop vs full-graph (Section 3)
- Masking sweep, not single point
- Cache hit/miss/latency numbers
- Class-imbalance handling method and its effect (Elliptic is highly imbalanced: ~2% illicit of labeled nodes)
- Train/test split strategy (temporal split is standard on Elliptic; must state whether this was used, to avoid a **data leakage** concern — see Section 12)

**Recommended experiments, prioritized:**

| Experiment | Purpose | Measure | Proves |
|---|---|---|---|
| 4-way hop ablation | Isolate ACE's effect | AUC/PR-AUC/F1/time/nodes processed | Whether adaptivity beats fixed/full graph |
| Masking sweep (0–100%, 25% steps), all models | Ground the "33% slower" claim | AUC per masking level, degradation slope | Whether ACE-GNN degrades more gracefully, and by how much |
| Cache instrumentation | Systems contribution | Hit rate, latency, memory | Whether caching gives real throughput benefit |
| Class-imbalance report | Basic evaluation rigor | Precision/Recall/Confusion matrix at fixed threshold | Whether "high AUC" hides poor minority-class recall |
| Temporal split verification | Rule out leakage | Train/test split boundaries by time step | Whether reported numbers are trustworthy |

---

## 6. Literature / Novelty Verification

Based on available search results (not exhaustive — treat as directional, not final):

- **Adaptive-hop / adaptive receptive field GNNs:** Established prior work exists and is an active area: GeniePath (AAAI 2019), GRARF / "Learning discrete adaptive receptive fields" (2021), STAR-GNN (WWW 2021), Selective-Hop GNNs (2024), ADRP-GNN (2025). Most learn the hop/receptive-field policy (via RL, attention, or a meta-learner); yours uses a fixed, hand/regression-weighted linear rule. **Our difference:** simpler, interpretable, non-learned heuristic. **Remaining novelty:** low — this is a simplification of, not an advance on, existing adaptive-hop methods.

- **Graph caching / cached subgraph computation for GNN inference:** No dedicated academic literature was found in this search confirming or denying prior art; this is standard systems/engineering practice (memoization) widely used in production ML systems generally. **Literature verification required** for any claim of novelty here — but in any case this should be framed as engineering, not research.

- **GCN fraud detection on Elliptic dataset:** **Very well established.** The original Weber et al. (2019) paper introduced this exact benchmark with GCN evaluation; multiple recent papers (2025–2026) continue to report GCN ROC-AUC in the ~0.95–0.96 range — matching your 0.9580 almost exactly. **This specific result (GCN on Elliptic, ~0.95+ AUROC) is not novel; it is a well-known, frequently-replicated baseline result.**

- **Robustness of GNNs to missing/masked features:** Established research area: Zhao & Akoglu's "missing features" evaluation setting (2020), GCNmf (2020), Feature Propagation (OpenReview 2021), and multiple 2023–2026 follow-ups. Comparing GNN robustness to tabular-model robustness under masking is a recognized experimental design, not a new idea. Applying it specifically to Elliptic + Gradient Boosting is a reasonable **application**, not a new method.

- **Adaptive computation in GNNs generally:** Established broader area (adaptive depth, adaptive receptive fields, early-exit GNNs); your work sits as a lightweight instance of this broader theme applied to a specific dataset and use case.

**Summary table:**

| Idea | Existing prior work | Our difference | Remaining novelty |
|---|---|---|---|
| Adaptive hop selection | GeniePath, GRARF, STAR-GNN, ADRP-GNN | Rule-based, 3-feature linear heuristic vs learned policy | Low |
| Graph caching | Literature verification required (general ML systems practice) | Applied to this pipeline | Not a research claim |
| GCN on Elliptic | Weber et al. 2019 and many follow-ups | Same architecture/dataset, similar AUC | None |
| Missing-feature robustness | Zhao & Akoglu 2020, GCNmf, Feature Propagation | Applied to Elliptic vs Gradient Boosting | Low–Moderate (as an applied comparison) |

---

## 7. Criterion 2 — Six-Page, Two-Column Document Feasibility

Feasible, but only if the dashboard/engineering content is kept minimal and results are expanded per Section 3/5.

**Suggested space allocation (approx., out of 6 pages / ~2 columns each):**

| Section | Space | Notes |
|---|---|---|
| Title, Authors, Abstract | 0.25 page | Abstract ≤200 words, must state exact contribution honestly |
| Keywords | few lines | GNN, fraud detection, adaptive context, Elliptic dataset |
| Introduction | 0.5 page | Motivate the cost/context tradeoff problem, not "fraud is bad" generalities |
| Related Work | 0.75 page | Cite adaptive-hop GNNs, Elliptic-GCN prior work, missing-feature robustness work — position honestly against them |
| Problem Statement + Research Gap | 0.4 page | One tight paragraph (use Section 2C draft) |
| Proposed Methodology (ACE + GCN, formally) | 1 page | Complexity formula, hop routing rule, architecture — this is your core content |
| Architecture diagram + caption | 0.5 page | See Section 11 |
| Experimental Setup | 0.5 page | Dataset stats, split strategy, hyperparameters, baselines |
| Results and Discussion | 1.25 pages | The ablation table (Section 3), masking sweep, cache metrics — this should be your *largest* results section |
| Conclusion + Future Work | 0.25 page | Honest about what remains proposed vs demonstrated |
| References | 0.5–0.6 page | ~15–20 real citations |

**What deserves the most space:** Methodology (ACE formalization) and Results/Discussion (the ablation and masking-sweep tables/figures) — these carry the actual evidentiary weight.

**What should be compressed:** Related Work (cite precisely, don't over-narrate), Introduction (avoid generic "fraud costs billions" filler).

**What should NOT be included in the 6 pages:** Dashboard screenshots beyond one small figure at most, UI walkthroughs, Indian IFSC/INR mapping details (mention in one sentence as a demo/visualization layer only, per Section 4), verification-workflow description, dossier-export formats.

**Essential figures/tables (target 4–5 total):**
1. Architecture diagram (Section 11)
2. Ablation results table (full-graph vs fixed-hop vs ACE vs ACE+cache)
3. Masking-sweep line chart (AUC vs masking % for ACE-GNN vs Gradient Boosting vs full-graph GCN)
4. Cache hit-rate/latency table or bar chart
5. (Optional) One small dataset statistics table

---

## 8. Criterion 3 — AI Content = 0%

This is not about evading detectors — it's about the document actually being your own understanding, written by you, defensible in your own words.

**Risks to actively guard against:**
- **Generic AI-sounding wording:** vague phrases like "leveraging the power of graph neural networks to revolutionize fraud detection." Faculty notice this style and it also signals you may not understand the specifics.
- **Unsupported claims:** any number or claim (like "33% slower degradation") that appears in the paper must trace to an actual computed value with a stated formula and script/output you can show.
- **Exaggerated novelty:** do not claim ACE is a "novel adaptive graph learning algorithm" — per Section 2, it is a rule-based heuristic; describe it as such.
- **Fabricated citations:** every citation must be a real paper you or your teammates actually read (at least the abstract/method), not just found via a citation-generation shortcut.
- **Results not actually produced:** every number in the results table must come from a script you personally ran; do not include placeholder/estimated numbers "to fill the table."
- **Methodology students cannot explain:** if any teammate cannot explain the complexity formula's three coefficients or why the cache design works, that section is a viva risk — practice explaining it in your own words before the review, not by reading from the paper.

**How to make the document genuinely reflect your work:**
- Write result numbers straight from your own experiment logs/output files, and keep those logs as backup evidence.
- Have each team member write the section corresponding to the code they personally wrote, in their own words, and then have another teammate try to explain it back — if they can't, the section needs simplification, not more polish.
- State clearly in the paper what is proposed-but-not-yet-run vs actually measured, rather than blurring the two (this is also what Section 1 and 3 require you to do internally first).

---

## 9. Criterion 4 — Viva / Explanation Readiness

For each item: Simple explanation → Technical explanation → Likely faculty question → Strong answer → Possible follow-up.

**Why graphs for fraud detection?**
Simple: Fraud often shows up as a *pattern of connections* (money moving through several accounts), not just one transaction's own attributes.
Technical: Graph structure encodes relational dependencies between transactions that tabular/i.i.d. models discard; GNN message passing lets each node's representation incorporate neighbor information.
Q: "Why not just use tabular features?" A: Elliptic's features already include one-hop aggregate statistics, but a GNN can learn *adaptive, multi-hop, task-specific* aggregation rather than the dataset creators' fixed manual aggregation.
Follow-up: "Then why doesn't your GNN beat Gradient Boosting on clean data?" — be ready: many published results show tabular models are competitive or better on Elliptic's clean, feature-rich setting; GNN's advantage shows specifically under missing-feature conditions (Section 6).

**Why GCN specifically (not GAT/GraphSAGE)?**
Simple: GCN is the simplest, most standard graph convolution — good baseline to build on.
Technical: Mean/normalized-Laplacian aggregation, no learned attention weights, fewer parameters, faster to train.
Q: "Did you compare against GAT?" A (honest): "Cannot be determined from the current implementation — GCN was our chosen and only trained/evaluated architecture." If not done, say so, don't guess.
Follow-up: "Isn't that a weak baseline set?" — see Section 12, this is a real weakness; acknowledge it and mention it as future work.

**What does ACE mean, and why 1/2/3 hops specifically?**
Simple: A rule that decides "how far to look" around a transaction based on how structurally complex it is.
Technical: A linear combination of degree, density, and time-recency scores maps to one of three discrete hop buckets via fixed thresholds (<0.30, 0.30–0.60, ≥0.60).
Q: "Why exactly three buckets, and why those threshold values?"
Strong answer only if you can state where 0.30/0.60 came from (grid search? arbitrary choice?). If you don't currently know: **do not invent a justification** — say "these thresholds were engineering choices; we have not yet run a sensitivity analysis" and note it as a limitation.
Follow-up: "What happens at exactly 0.30?" — know the boundary behavior of your own code.

**Where did the logistic-regression weights (0.7665/0.2237/0.0098) come from?**
Q you must be able to answer precisely: what data was this regression fit on, what was the target/label, what convergence/validation was done?
If this cannot be answered from the codebase (the summary gives no calibration procedure), this is a **real vulnerability** — flag it internally now (see Modification 5, Section 2F) and either fix it or be ready to honestly say "these were calibrated on [X]; we can show the fitting script."

**What does top-k mean here?**
Simple: Keep only the k=10 most-connected nodes in the extracted local subgraph.
Technical: Degree-based induced subgraph sampling.
Follow-up: "Why degree and not another centrality measure (betweenness, PageRank)?" — be ready to say this was a simplicity/speed choice.

**What does the cache store, hit vs miss, validity?**
Simple: Once a transaction's local subgraph has been extracted, save it so it's not recomputed.
Technical: In-memory key→subgraph store keyed presumably by transaction/node ID.
Q: "What happens if the underlying graph changes (new edges added by streaming)?" — **this is a strong follow-up question.** If cache invalidation on graph updates is not implemented, say so explicitly; this is a known limitation (see Section 12), not something to paper over.

**Why is adaptive context better than fixed context?**
Only defensible **after** you run the ablation in Section 3. Until then, the honest answer is "this is our hypothesis; the isolating experiment is [pending/in progress]."

**Why does the baseline (full-graph) GCN perform well?**
Full-graph message passing has access to the maximum possible structural context, at the cost of compute; on a graph of this size (203K nodes) full-graph inference is still tractable, which is why it beats the subgraph-restricted variant in the reported comparison.

**How does feature masking work, and is the mapped Indian data real?**
See Sections 5 and 4 respectively — answer exactly as written there; do not overstate.

**Limitations of the system (be ready to volunteer, not just answer):**
- No isolating experiment yet demonstrates ACE's own contribution.
- Deployed model doesn't use ACE.
- Threshold/weight calibration procedure not documented/justified.
- Cache invalidation strategy under graph updates undetermined.
- No baseline beyond Gradient Boosting; no GAT/GraphSAGE/EvolveGCN comparison.
- Single masking data point, not a sweep.
- Indian banking layer is illustrative only, not evaluated data.

---

## 10. Criterion 6 — Simulation Code Submission Readiness

Cannot fully evaluate without the actual code, but based on the summary:

| Check | Assessment |
|---|---|
| Reproducibility | Cannot be determined — no mention of random seed control |
| Dependencies | Cannot be determined — no requirements.txt/environment file mentioned in summary; must include one |
| Hard-coded parameters | Likely present (thresholds 0.30/0.60, top-k=10, dropout 0.5) — should be moved to a config file or clearly documented at the top of scripts |
| Dataset paths | Must confirm all paths are relative, not machine-specific absolute paths |
| Missing documentation | Add a top-level README explaining how to run training, evaluation, and the dashboard end-to-end |
| Configuration | Recommend centralizing ACE thresholds, model hyperparameters, and file paths into a single config (YAML/JSON/py-config) |
| Comments | Ensure the complexity-score formula and hop-routing logic are commented with rationale, since faculty will read this code |
| Training/inference separation | Appears separated (`models/` training pipeline vs `app/predictor.py` inference) — good, keep this |
| Random seeds | Must explicitly set and document (NumPy/PyTorch/CUDA) for reproducible metrics |
| Result generation | Provide a single script that regenerates `results/evaluation.md`-style output from scratch, so faculty (or another student) can rerun it |
| Whether another student could run it | Only if: environment file exists, paths are relative, and a clear run order (data prep → train → evaluate → dashboard) is documented |

**Practical corrections to make before submission:** add `requirements.txt` / `environment.yml`; add a top-level `README.md` with exact run commands; set and document random seeds in training scripts; extract magic numbers (0.30, 0.60, top-k=10, dropout=0.5, learning rate, epochs) into one config location; ensure `tests/` (18 tests mentioned) actually run cleanly with `pytest` from a clean checkout.

---

## 11. Criterion 7 — Architecture Diagram

Recommended logical flow for draw.io, strictly based on implemented components:

```
[Elliptic Raw Data: nodes, edges, 49 timesteps]
        │
        ▼
[Graph Construction: NetworkX/PyG graph object]
        │
        ▼
[ACE: Complexity Scoring] → degree_score, density_score, time_score
        │  (weighted sum → hop bucket: 1/2/3)
        ▼
[Cache Lookup] ──► HIT ──► [Cached Subgraph] ─┐
        │ MISS                                 │
        ▼                                      │
[Top-k Induced Subgraph Extraction]             │
        │                                      │
        ▼                                      │
[Store in Cache] ────────────────────────────►[Merge]
                                                 │
                                                 ▼
                                    [GCN: 165 → 64 → 2, ReLU, Dropout]
                                                 │
                                                 ▼
                                       [Prediction: licit/illicit]
                                                 │
                        ┌────────────────────────┼─────────────────────────┐
                        ▼                        ▼                         ▼
              [Investigation: chain           [Evaluation:            [Streaming Path:
               tracer, beam search,          ROC-AUC/PR-AUC/F1,       LiveStreamFeed,
               dossier report]               masking sweep,          replay/simulate
                        │                     baseline comparison]    transactions]
                        ▼
              [Presentation Layer:
               IFSC/INR/synthetic-identity
               mapping — visualization only]
```

**Include in the academic diagram:** raw data → graph construction → ACE scoring → cache hit/miss branch → subgraph extraction → GCN → prediction → investigation/evaluation/streaming branches. Clearly label the cache hit and cache miss paths separately, since that distinction is central to your efficiency claim.

**Omit from the academic diagram:** Streamlit page names, PyVis rendering details, dashboard CSS/theme, verification-workflow button states (Approve/Flag/Dismiss), and the geographic map rendering — these are implementation/UI details, not architecture.

---

## 12. Technical and Academic Weakness Audit

| Problem | Severity | Why it matters | Exact correction |
|---|---|---|---|
| Deployed model (full-graph GCN) doesn't use ACE | High | Undermines the paper's central claim; reported headline metrics are not attributable to the proposed method | Report ACE-GNN's own metrics separately and prominently, run the ablation in Section 3, and be explicit in the paper about which model produced which number |
| No formula given for "33% slower degradation" | High | Unverifiable, easily challenged in viva | State the exact formula (Section 5) and recompute from a masking sweep |
| Single data point for masking claim | High | Cannot support a "degradation rate" claim from one point | Run 0/25/50/75/100% masking sweep for all models |
| No isolating ablation for ACE (fixed-hop or full-graph under same conditions) | High | Core to Section 3's finding — without it, ACE's contribution is unproven | Run the 4-way ablation table |
| Only one non-graph baseline (Gradient Boosting) | Medium | Limits how strong "GNN beats tabular under masking" claim can be; also no GAT/GraphSAGE comparison to justify choice of plain GCN | Add at least one more graph baseline (fixed-hop GCN counts) and, if time allows, GAT |
| Logistic regression weights (0.7665/0.2237/0.0098) unexplained | Medium | Faculty will treat unexplained coefficients as a red flag / possible fabrication risk | Document the calibration data, target variable, and fitting procedure; if none exists, run one or explicitly label the weights as a heuristic choice, not "calibrated" |
| No stated train/test split strategy | High (potential) | Elliptic's standard practice is a **temporal split** (train on early time steps, test on later ones); using a random split would leak future information into training and inflate metrics | Explicitly state and verify a temporal split (e.g., train on steps 1–34, test on steps 35–49, matching common practice) |
| No class-imbalance handling mentioned | Medium | Elliptic is ~2% illicit among labeled nodes; a high ROC-AUC can co-exist with poor minority-class recall | Report precision/recall/confusion matrix at a chosen operating threshold, and state whether class weighting, oversampling, or focal loss was used |
| Cache invalidation under streaming updates undetermined | Medium | If new edges/nodes are added by the live stream, stale cached subgraphs could silently produce wrong predictions | Document or implement a cache-invalidation policy tied to graph updates; state this explicitly if not yet handled |
| "Adaptive Context Extraction" name implies more novelty than the mechanism (linear rule + fixed thresholds) delivers | Medium | Risk of being seen as overclaiming/rebranding a known idea | Frame explicitly in the paper as "a lightweight, rule-based instance of adaptive receptive-field selection" with citations to prior adaptive-hop GNN work |
| Indian IFSC/INR layer could be misread as evaluation data | High (integrity risk) | Faculty may (reasonably) ask if you evaluated on real Indian data; a wrong answer here is a serious credibility problem | Use exact phrasing from Section 4 in both paper and viva |
| Reproducibility (seeds, environment, config) undocumented | Medium | Required by Criterion 6; also a general expectation of any experimental paper | Add seeds, requirements file, README (Section 10) |
| Dashboard-heavy description in the codebase summary vs thin methodology description | Low–Medium | Suggests effort may be currently weighted toward UI over the core scientific question | Rebalance remaining time toward the ablation/results work (Section 2F), not further dashboard polish |

---

## 13. Final Evaluation Table

| Criterion | Score /10 | Status | Main issue |
|---|---:|---|---|
| Innovation | 3 | Borderline | Every component individually established; ACE's own contribution unproven |
| Six-page feasibility | 7 | Feasible | Feasible if dashboard content is cut and results section is expanded |
| Actual implementation | 7 | Solid | Real, working, non-trivial system engineering |
| Results | 3 | Weak | Single-config metrics, single masking point, no isolating ablation |
| Viva readiness | 5 | Depends on team | Fine if team can explain calibration/cache/split honestly; risky if not |
| Code/reproducibility | Cannot be scored without code | Undetermined | Add seeds, config, README, environment file |
| Architecture | 6 | Adequate | Real pipeline exists; needs a clean, non-UI academic diagram |
| **Overall project** | **4–5** | **Borderline** | Strong engineering, unproven core research claim |

### Biggest strengths (max 5)
1. A genuinely working, end-to-end system (data → GNN → investigation → dashboard) — real engineering effort.
2. Correct, standard choice of dataset and baseline metrics roughly matching published GCN-on-Elliptic results (a good sanity check that the pipeline is sound).
3. Feature-masking robustness experiment design is sensible and grounded in a real evaluation tradition.
4. Investigation tooling (chain tracing, dossier generation) is a thoughtful applied addition beyond a bare classifier.
5. Caching architecture shows systems-level thinking about real-time deployment constraints.

### Biggest weaknesses (max 5)
1. ACE's own contribution to the reported results is not demonstrated — the deployed model bypasses ACE.
2. No isolating ablation (fixed-hop / full-graph / ACE / ACE+cache).
3. "33% slower degradation" claim lacks a stated formula and is based on a single masking point.
4. Calibration/justification for ACE's logistic-regression weights and 0.30/0.60 thresholds is undocumented.
5. Risk of conflating engineering/UI work (dashboard, Indian mapping) with research novelty in the paper.

### Must-fix issues (highest → lowest priority)
1. Run the 4-way ablation isolating ACE's contribution (Section 3).
2. Define and recompute the masking-degradation formula across a full sweep, not one point (Section 5).
3. Correctly and conservatively describe the Indian banking layer in the paper and rehearse the viva answer (Section 4).
4. Document/justify (or explicitly label as heuristic) the ACE calibration weights and thresholds.
5. Verify and state the train/test split strategy (temporal, per standard Elliptic practice) to rule out leakage.

### Should-fix issues (highest → lowest priority)
1. Add cache hit/miss/latency instrumentation and report it.
2. Add at least one additional baseline (fixed-hop GCN at minimum; GAT if time permits).
3. Report precision/recall/confusion matrix at a chosen threshold, given class imbalance.
4. Clean up code: seeds, config file, requirements.txt, README (Section 10).
5. Draft the architecture diagram per Section 11, excluding UI details.

### Nice-to-have improvements (only if time permits)
1. Sensitivity analysis on the 0.30/0.60 hop thresholds.
2. GAT/GraphSAGE comparison in addition to GCN.
3. Additional masking mechanisms (structured/column-wise vs random masking).
4. Formal complexity/Big-O statement of ACE vs full-graph inference cost.

---

## 14. Final Innovation Verdict

**Verdict: BORDERLINE.**

As currently described, the project is a well-engineered, functioning system built on entirely established individual techniques (rule-based adaptive-hop selection, degree-based subgraph extraction, caching, a standard 2-layer GCN, and a feature-masking robustness evaluation), applied to a well-studied benchmark (Elliptic) with results that closely match already-published numbers for a plain full-graph GCN. The one place a genuine, if modest, contribution could exist — showing that adaptive context selection (ACE) meaningfully changes accuracy, robustness, or efficiency relative to fixed-hop or full-graph alternatives — is exactly the comparison the current results do not contain, since the deployed/reported model bypasses ACE entirely. This makes the project, in its current state, closer to a strong applied-systems/engineering project than a novel research contribution, which is a real problem given "new and innovative" is the faculty's highest-priority criterion.

**Minimum realistic changes to move this to YES:**
1. Complete the 4-way ablation (Section 3) and report it as the paper's central table — this is the single change most likely to convert "system with a name" into "evidence-backed method."
2. Run and report the full masking sweep with an explicitly defined degradation formula (Section 5).
3. Reframe the paper's contribution claim precisely as in Section 2A — an applied/evaluation contribution, not a new algorithm — supported by the above two experiments.
4. Ensure every team member can explain the ACE calibration, cache design, and split strategy without reading from the paper (Section 9), since viva performance is graded independently of the document.

If items 1–2 are completed and show ACE materially outperforms fixed-hop/full-graph alternatives on at least one axis (accuracy, robustness, or efficiency), the project moves credibly toward **YES**. If the ablation instead shows ACE performs the same as or worse than simpler alternatives, that is still a legitimate, honestly-reportable finding — better to present a correctly-scoped negative/neutral result than an unsupported positive claim.
