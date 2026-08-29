# ACE-GNN · Financial Fraud Detection

**Adaptive Context Extraction (ACE) for efficient graph-based financial fraud
detection using Graph Neural Networks**, with an investigation dashboard that
projects detected fraud chains onto the real Indian banking network.

Built on the [Elliptic Bitcoin dataset](https://www.kaggle.com/datasets/ellipticco/elliptic-data-set)
(203,769 transactions · 234,355 directed money-flow edges · 49 time steps).

---

## What it does

1. **ACE adaptive context** — a calibrated structural-complexity score routes
   each transaction to a 1–3 hop neighbourhood before inference, so expensive
   context is spent only where the graph is unusual.
2. **GCN scoring** — a 165→64→2 GCN (`torch-geometric`) scores every
   transaction; the deployed checkpoint was selected by a controlled bake-off
   (see `results/evaluation.md`).
3. **Chain tracing** — from a flagged transaction, beam-search reconstructs
   root → hops → end-account money-flow legs.
4. **Indian banking projection** — deterministic SHA-256 mapping places every
   transaction at a real IFSC branch (137k geocoded branches) with synthetic
   account holders and INR amounts.
5. **Fraud-ops dashboard** — Streamlit app: live stream monitor, chain map of
   India, case dossier generation, officer verification workflow.

## Quick start

```powershell
python -m venv .venv
.venv\Scripts\pip install -r requirements.txt

# run the dashboard
.venv\Scripts\streamlit run src/dashboard/app.py

# run the test suite (18 tests)
.venv\Scripts\python -m pytest tests -q
```

> CUDA note: install torch first via
> `pip install torch --index-url https://download.pytorch.org/whl/cu130`,
> then the rest resolves normally. CPU-only works too.

## Repository layout

```
src/
  ace/            adaptive context extraction (calibrated weights)
  models/         GCN + training scripts (baseline & ACE variants)
  evaluation/     splits, model bake-off, ACE calibration
  app/            predictor service used by the dashboard
  stream/         transaction stream + banking identity mapping
  investigation/  chain tracer, report/markdown/HTML dossier
  data/           IFSC branch loading helpers
  dashboard/      Streamlit multipage UI (theme = opencode.ai style)
data/
  raw/ processed/ Elliptic dataset + graph pickle + geocoded branches
results/
  models/         checkpoints (.pt) + training predictions
  metrics/        bake-off & calibration artifacts (JSON/CSV)
  figures/        ROC / PR curves
  investigations/ generated case dossiers (md + html + json)
tests/            pytest suite
```

## Key results

| Model (matched adaptive-subgraph inference) | ROC-AUC | PR-AUC | F1 |
|---|---|---|---|
| Baseline GCN (deployed) | **0.958** | **0.955** | **0.889** |
| ACE-GNN subgraph-trained | 0.930 | 0.915 | 0.847 |

Full methodology, confusion matrices and the (negative-result) analysis are in
[`results/evaluation.md`](results/evaluation.md).

## Ethics

Investigation-support prototype only — automated analysis is advisory,
never an accusation. Every case ends at a human verification officer.
