"""
Consistency tests for results/focused/: every summary the dashboard shows is recomputed from the per-seed
(or raw) CSVs and compared with the written files.

    .venv/Scripts/python -m pytest tests/test_focused_results.py -q
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
FOC = ROOT / "results" / "focused"

from src.dashboard.research import data as D  # noqa: E402
import focused_stats as FS  # noqa: E402

need = lambda *f: pytest.mark.skipif(not all((FOC / x).exists() for x in f), reason=f"missing {f}")  # noqa: E731


def close(a, b, cols):
    for c in cols:
        x, y = a[c].to_numpy(float), b[c].to_numpy(float)
        assert np.allclose(x, y, equal_nan=True, rtol=1e-9, atol=1e-12), c


@need("budget_sweep_per_seed.csv", "budget_sweep_summary.csv")
def test_budget_summary_matches_per_seed():
    per = pd.read_csv(FOC / "budget_sweep_per_seed.csv", dtype={"budget": str})
    written = pd.read_csv(FOC / "budget_sweep_summary.csv", dtype={"budget": str}).set_index("config").sort_index()
    re = D.budget_summary(per).set_index("config").sort_index()
    assert list(re.index) == list(written.index)
    close(re, written, [c for c in written.columns if c.endswith(("_mean", "_sd")) or c == "n_seeds"])


@need("budget_sweep_per_seed.csv", "budget_sweep_summary.csv")
def test_sd_is_sample_sd():
    per = pd.read_csv(FOC / "budget_sweep_per_seed.csv")
    g = per[per.config == per.config.iloc[0]].pr_auc
    s = pd.read_csv(FOC / "budget_sweep_summary.csv").set_index("config").loc[per.config.iloc[0], "pr_auc_sd"]
    if len(g) > 1:
        assert np.isclose(s, np.std(g.values, ddof=1))


@need("budget_sweep_per_seed.csv", "budget_sweep_tests.csv")
@pytest.mark.parametrize("family", ["ACE_vs_Random", "ACE_vs_Inverse"])
def test_budget_tests_match_dashboard_recompute(family):
    per = D.budget_df()
    written = pd.read_csv(FOC / "budget_sweep_tests.csv", dtype={"budget": str})
    w = written[written.family == family].set_index(["metric", "budget"]).sort_index()
    r = D.budget_tests(per, family).set_index(["metric", "budget"]).sort_index()
    close(r, w.loc[r.index], ["n", "delta", "ci_lo", "ci_hi", "p_t", "p_wilcoxon", "dz", "p_holm"])
    assert (r.significant_holm.values == w.loc[r.index].significant_holm.values).all()


@need("budget_sweep_per_seed.csv")
def test_paired_delta_definition():
    per = D.budget_df()
    a = per[per.config == "ace_default"].set_index("seed").pr_auc
    b = per[per.config == "rand_default"].set_index("seed").pr_auc
    s = sorted(set(a.index) & set(b.index))
    if not s:
        pytest.skip("default budget not run yet")
    t = D.budget_tests(per)
    row = t[(t.metric == "pr_auc") & (t.budget == "default")].iloc[0]
    assert np.isclose(row.delta, (a.loc[s] - b.loc[s]).mean())


@need("budget_sweep_per_seed.csv", "head_to_head_tests.csv")
def test_head_to_head_matches():
    per = D.budget_df()
    w = pd.read_csv(FOC / "head_to_head_tests.csv").set_index(["metric", "a"]).sort_index()
    r = D.head_to_head(per).set_index(["metric", "a"]).sort_index()
    close(r, w.loc[r.index], ["n", "delta", "ci_lo", "ci_hi", "p_t", "p_holm"])


@need("depth_matched_per_seed.csv", "depth_matched_summary.csv", "depth_matched_tests.csv")
def test_depth_summary_and_tests():
    per = pd.read_csv(FOC / "depth_matched_per_seed.csv")
    w = pd.read_csv(FOC / "depth_matched_summary.csv").set_index("config").sort_index()
    r = FS.summarise(per, ["config", "layers", "context"]).set_index("config").sort_index()
    close(r, w, [c for c in w.columns if c.endswith(("_mean", "_sd"))])
    wt = pd.read_csv(FOC / "depth_matched_tests.csv").set_index(["metric", "a", "b"]).sort_index()
    rt = D.depth_tests(per).set_index(["metric", "a", "b"]).sort_index()
    close(rt, wt.loc[rt.index], ["n", "delta", "p_t", "p_holm"])


@need("budget_sweep_per_seed.csv", "budget_thresholds.json")
def test_routing_hops_match_thresholds():
    """Hop shares stored per run must equal what the frozen thresholds produce on the test split."""
    T = json.loads((FOC / "budget_thresholds.json").read_text())
    R = D.routing_frame()
    te = R.split == "test"
    per = D.budget_df()
    for b, v in T.items():
        hop = D.route_hops(R.C.values, v["ace"]["t1"], v["ace"]["t2"])[te]
        rows = per[per.config == f"ace_{b}"]
        if len(rows):
            assert np.isclose(rows.hop1.iloc[0], (hop == 1).mean())
            assert np.isclose(rows.hop3.iloc[0], (hop == 3).mean())


@need("budget_sweep_per_seed.csv")
def test_random_matched_has_ace_proportions():
    per = D.budget_df()
    for b in D.budget_order():
        a, r = per[per.config == f"ace_{b}"], per[per.config == f"rand_{b}"]
        if len(a) and len(r):
            for h in ("hop1", "hop2", "hop3"):
                assert np.allclose(r[h].values, a[h].iloc[0], atol=1e-12)


@need("latency_v2_raw.csv", "latency_v2.csv", "latency_v2_by_degree.csv")
def test_latency_summaries_match_raw():
    raw = pd.read_csv(FOC / "latency_v2_raw.csv")
    w = pd.read_csv(FOC / "latency_v2.csv").set_index("strategy")
    for s, g in raw.groupby("strategy"):
        assert np.isclose(w.loc[s, "e2e_ms_median"], g.e2e_ms.median())
        assert np.isclose(w.loc[s, "e2e_ms_p95"], np.percentile(g.e2e_ms, 95))
        assert np.isclose(w.loc[s, "e2e_ms_sd"], g.e2e_ms.std(ddof=1))
        assert np.allclose(g.e2e_ms, g.route_ms + g.extract_ms + g.tensor_ms + g.forward_ms)
    wb = pd.read_csv(FOC / "latency_v2_by_degree.csv").set_index(["strategy", "bucket"])
    for (s, b), g in raw.groupby(["strategy", "bucket"]):
        assert int(wb.loc[(s, b), "n"]) == len(g)
        assert np.isclose(wb.loc[(s, b), "e2e_ms_median"], g.e2e_ms.median())
    # same transaction list for every strategy
    sets = [set(g.txId) for _, g in raw.groupby("strategy")]
    assert all(x == sets[0] for x in sets)


def test_callout_never_claims_without_significance():
    t = pd.DataFrame(dict(metric="pr_auc", budget=["a", "b"], n=[10, 10], delta=[0.05, -0.02],
                          ci_lo=[-0.01, -0.05], ci_hi=[0.11, 0.01], p_holm=[0.2, 0.6], significant_holm=[False, False]))
    txt = D.budget_callout(t)
    assert "no budget at which ACE has significantly higher" in txt
    assert "better" not in txt and "outperform" not in txt and "superior" not in txt
    t.loc[0, ["p_holm", "significant_holm"]] = [0.01, True]
    assert "significantly higher PR-AUC than Random-Matched at budget(s) a" in D.budget_callout(t)
