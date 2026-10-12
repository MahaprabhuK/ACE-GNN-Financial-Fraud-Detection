# Paper number check

Value pool: 42,546 distinct numbers from results/focused, results/final, results/v2.

## Routing paper macros (recomputed from CSVs)

76/76 macros match their recomputed value.

## Cascade paper tables (paper/generated/tables.tex)

Regenerated from the saved predictions by src/evaluation/run_v2_confirm_analysis.py into a temp directory: **identical** to the file the paper inputs.

## LaTeX lint: paper/ace_routing_ieee.tex

No undefined citations, references, inputs or graphics.

## paper/ace_routing_ieee.tex

319/319 printed decimal numbers match a value in the result files.

## LaTeX lint: paper/final_ieee_submission.tex

No undefined citations, references, inputs or graphics.

## paper/final_ieee_submission.tex

304/306 printed decimal numbers match a value in the result files.

Unmatched (derived quantities to check by hand, or errors):

|   number | context                                                                                                              |
|---------:|:---------------------------------------------------------------------------------------------------------------------|
|   0.9324 | Cascade, Random-matched GNN & -0.001 [-0.013, +0.012] & 4/5 & 10/15 & 0.9324 & -- \\ GNN, ACE context vs.\ GNN, Fixe |
|   0.0379 | vs.\ Best GNN (val.-selected) & +0.048 [+0.004, +0.092] & 1/1 & 5/5 & 0.0379 & -- \\ ACE cascade (ours) vs.\ Cascade |
