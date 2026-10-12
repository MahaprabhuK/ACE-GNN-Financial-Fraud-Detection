# Citation audit (2026-10-11)

Scope: every reference in `paper/final_ieee_submission.tex` (cascade paper), `src/paper/build_ieee_docx.py`
(the source of `paper/ACE_Cascade_IEEE.docx/.pdf`), `paper/draft.md`, and the new routing paper
`paper/ace_routing_ieee.tex`. Verified records are in `paper/references.bib`, with the source above each entry.
Pre-audit copies are in `paper/archive/*_pre_citation_audit_2026-10-11.*`.

## Read this first: what could not be fully verified

| Item | Problem | Action taken |
|---|---|---|
| **yan2025** (Selective-Hop GNN, Neurocomputing 616) | Metadata **verified** (Crossref). **Abstract and full text could not be retrieved**: ScienceDirect returned 403, Semantic Scholar and Crossref hold no abstract, and a web search found no other copy. The claim attached to it ("filters multi-hop features under heterophily") **could not be checked**. | **Removed** from the cascade paper (.tex + docx builder) and draft.md. Kept in `references.bib` only as a verified record. Re-add once you can confirm the claim from the paper. |
| research-desk reference-lookup tool | Every call failed with a local SSL certificate error (OpenAlex/arXiv). | Checks were done directly against Crossref, the arXiv API, Semantic Scholar, publisher/proceedings pages and full-text PDFs instead. |
| hamilton2017 page numbers | The NeurIPS proceedings page lists no pages. draft.md had "pp. 1024–1034". | Pages **removed** rather than guessed. |
| wang2022 author 4 | jds-online.org shows only 3 of 4 author names; Crossref and arXiv both list Rui Song as 4th author. | Kept Rui Song (two authoritative sources agree). |

No reference was **NOT FOUND**: all 17 exist as cited works.

## Per-reference table

| Key | Status | What was checked | Source | Changes made | Claim check |
|---|---|---|---|---|---|
| weber2019 | **CORRECTED** | authors, title, venue, year; full text (dataset section 2.1, results section 4, discussion 5) | arXiv:1908.02591 (PDF text) | Title: "…for financial **fraud detection**" → "…for financial **forensics**" (.tex, draft.md). draft.md author list: "M. Shen" → "C. E. Leiserson" (7 authors). No archival proceedings exist; workshop + arXiv id cited. | **FAILED → rewritten.** "Elliptic showed early gains for graph models over tabular baselines" (.tex) and "early graph models outperformed several tabular baselines" (docx) are contradicted: Weber found RF best, GCN beat only LR ("Random Forest… outperforms GCN"). Rewritten to say exactly that. draft.md "subsequent analyses… tabular competitive [1]" misattributed → rewritten. draft.md "most conservative protocol… prior work used random splits" **contradicted** (Weber used a temporal 1–34 / 35–49 split) → removed. Dataset stats (203,769 nodes; 234,355 edges; 49 steps; 4,545 illicit; 42,019 licit; 94 local incl. time step + 72 aggregated; no cross-step edges; dark market closed at step 43) **match**. "Large" dark market not in source → removed. |
| kipf2017 | VERIFIED | authors, title, venue (ICLR 2017 per arXiv comment), year | arXiv:1609.02907 | none | Cited as a generic GNN reference: OK. |
| hamilton2017 | CORRECTED (minor) | authors, title, venue (NIPS 30), year | papers.nips.cc proceedings page; arXiv:1706.02216 | Venue written as "Adv. Neural Inf. Process. Syst. 30 (NIPS)"; unverifiable page numbers removed (draft.md). | "two-layer GraphSAGE": the method is GraphSAGE (abstract): OK. |
| velickovic2018 | VERIFIED | all 6 authors, title, venue (ICLR 2018 per arXiv comment) | arXiv:1710.10903 | Full author list added to .tex | Generic GNN reference: OK. |
| liu2019 (GeniePath) | CORRECTED (completed) | authors, title, venue, vol, pages, DOI | Crossref 10.1609/aaai.v33i01.33014424; abstract (Semantic Scholar) | vol 33, pp. 4424–4431 added | "learns adaptive receptive field with breadth/depth functions" matches abstract: OK. |
| ma2021 (STAR-GNN) | CORRECTED | authors, title, venue, pages, DOI | Crossref 10.1145/3442381.3449896; abstract | draft.md pages 3432–3442 → **2438–2447** | Abstract: "adaptively construct a receptive field for each node with structural information": OK. |
| ma2023 (GRARF) | CORRECTED | authors, title, journal, vol/issue/article no., DOI | Crossref 10.1007/s11432-021-3443-y; abstract via paperswithcode listing | draft.md had the 6-author arXiv list (+ L. Xu, Y. Li). The **published** version has 4 authors (Ma, Li, Song, Shi): corrected. vol 66, no 12, Art. 222101 added. | Abstract: discrete node selection from multi-hop neighbourhoods via RL. "selects **hops** with RL" (docx) → "selects multi-hop **neighbours** with RL". OK after fix. |
| yan2025 | VERIFIED metadata / **claim UNVERIFIED** | authors, title, journal, vol, article no., DOI | Crossref 10.1016/j.neucom.2024.128812 | removed from papers (see top) | Could not check: no accessible abstract. |
| gao2025 (ADRP-GNN) | CORRECTED (completed) | authors, title, journal, vol, article no., DOI | Crossref 10.1016/j.neunet.2025.107658; abstract | vol 190, Art. 107658 added | Abstract: meta-learner realises an adaptive receptive field over a one-layer multi-hop convolution. "picks a depth" (docx) softened to "sets each node's receptive field over multi-hop convolutions". OK after fix. |
| zeng2020 (GraphSAINT) | VERIFIED | authors, title, venue (ICLR 2020 per arXiv comment) | arXiv:1907.04931 + abstract | none | Abstract: training method that samples subgraphs to build minibatches. "bounds training cost, not per-query inference cost" is our characterisation, consistent with the abstract: OK. |
| chiang2019 (Cluster-GCN) | CORRECTED (completed) | authors, title, venue, pages, DOI | Crossref 10.1145/3292500.3330925; abstract | pp. 257–266; hyphenated given names | Abstract: SGD **training** on clustered subgraphs: OK. |
| dou2020 (CARE-GNN) | CORRECTED | authors, title, venue, pages, DOI | Crossref 10.1145/3340531.3411903; abstract | draft.md had an **invented title** ("…via locally homophilous edges (CARE-GNN)") → real title | Abstract: label-aware similarity + RL to choose **how many neighbours** to select. It is neighbour selection, not hop depth. .tex and docx said "These methods use a fixed neighbourhood radius". Rewritten to: they choose which neighbours within a fixed number of layers, not how many hops. |
| liu2021 (PC-GNN) | CORRECTED (completed) | authors, title, venue, pages, DOI | Crossref 10.1145/3442381.3449989; abstract | pages added; "(PC-GNN)" removed from title (draft.md) | Abstract: label-balanced sampler + neighbourhood sampler for class imbalance: OK. |
| liu2020 (GraphConsis) | CORRECTED (completed) | authors, title, venue, pages, DOI | Crossref 10.1145/3397271.3401253; abstract | full venue + pages | Abstract: context/feature/relation inconsistency: OK ("relation inconsistency" broadened to "inconsistency"). |
| huang2022 (DGraph) | **CORRECTED** | authors, title, venue, pages, DOI | Crossref 10.52202/068431-1654; arXiv:2207.03579 abstract | **Key renamed** `tang2022` → `huang2022` (first author is Huang, not Tang). Venue → NeurIPS 35, pp. 22765–22777 ("Datasets and Benchmarks Track" not confirmed by Crossref, so dropped). | Abstract: ~3M nodes, real-world financial dynamic graph for anomaly detection. "larger financial anomaly benchmark": OK. |
| wang2022 | **CORRECTED** | authors, title, journal, vol/issue/pages, DOI | Crossref 10.6339/22-jds1047; jds-online.org; arXiv:2111.15367 | **Key renamed** `wang2021` → `wang2022`; arXiv preprint → **published version** (J. Data Sci. 20(2):111–134, 2022) | Survey of GNNs in finance (abstract): OK. |
| viola2001 | CORRECTED (completed) | authors, title, venue, vol, pages, DOI; abstract from full text | Crossref 10.1109/cvpr.2001.990517; CVPR 2001 PDF | vol 1, pp. I-511–I-518 | Abstract: cascade discards background quickly and spends computation on promising regions. Matches "cheap model first, expensive only on hard/positive-looking cases": OK. |

## Internal consistency (cascade paper)

- `\cite` keys == `\bibitem` keys (16 each), no duplicates, no orphans (checked by script).
- Bibliography reordered by first citation (IEEE numbering): kipf2017, hamilton2017, velickovic2018, weber2019,
  dou2020, liu2021, liu2020, huang2022, wang2022, liu2019, ma2021, ma2023, gao2025, zeng2020, chiang2019, viola2001.
- `paper/ACE_Cascade_IEEE.docx` rebuilt (16 references) and the PDF re-exported through Word.
- LaTeX compilation: **not possible on this machine** (no TeX distribution installed). See FOCUSED_RESULTS.md.

## New citations

No new references were added. The routing paper uses only entries from `paper/references.bib` verified above.
