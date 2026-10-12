import json
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Speed", "How long one prediction takes, from receiving a transaction to the fraud score, split into "
         "its steps. Measured one transaction at a time, the way a live system would score it.")
ui.sidebar(metric=False)
ui.missing("lat", "lat_deg", "env")
ui.answer_for("latency")
ui.how_to_read(
    "- **Top chart:** typical (median) time per prediction for each strategy, split into steps: deciding the "
    "depth (*routing*, ACE only), collecting the neighbourhood (*extraction*), preparing the data (*transfer*) and "
    "running the model (*forward*). Lower is faster.\n"
    "- **Middle chart:** the same time for ordinary transactions and for the busiest 1% (*hubs*, the most "
    "connected transactions). This is where ACE's extra scoring step shows.\n"
    "- **Bottom table:** earlier latency numbers from the project, with the reason each is considered unreliable.")

L = pd.read_csv(D.P["lat"])
B = pd.read_csv(D.P["lat_deg"])
env = json.loads(D.P["env"].read_text())
n_tx = env["n_transactions"]
SRC = f"Source: {D.rel(D.P['lat'])}, n={n_tx} transactions × 1 model (seed 42)"
st.caption(f"Measured on {env['gpu']} (CUDA {env['cuda']}, torch {env['torch']}) after {env['warmup']} warm-up "
           "runs, with the GPU synchronised before each timer.")

ui.theme.section("TIME PER PREDICTION, BY STEP")
parts = [("route_ms_median", "routing (ACE's score)", "#5c5b55"),
         ("extract_ms_median", "collecting the neighbourhood", "#c3c2b7"),
         ("tensor_ms_median", "preparing data for the GPU", D.COLORS["Random-Matched"]),
         ("forward_ms_median", "running the model", D.COLORS["ACE"])]
fig = go.Figure([go.Bar(x=L.strategy, y=L[c], name=n, marker_color=col, marker_line=dict(color="#0a0b0e", width=2),
                        hovertemplate="%{x}<br>" + n + ": %{y:.3f} ms<extra></extra>")
                 for c, n, col in parts])
fig.update_layout(barmode="stack", yaxis_title="milliseconds (lower is faster)",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
st.plotly_chart(D.style(fig, 420), width="stretch")
st.caption(SRC + ". Bars stack the typical (median) time of each step; the median total is in the table below.")

ui.theme.section("ORDINARY TRANSACTIONS VS THE BUSIEST 1%")
BUCKET_LABEL = {"low (<P50)": "few links (below median)", "mid (P50-P99)": "more links (median to top 1%)",
                "hub (top 1%)": "busiest 1% (hubs)"}
buckets = list(BUCKET_LABEL)
stat_label = st.radio("Show", ["typical time (median)", "slow cases (95th percentile)"], horizontal=True)
stat = "e2e_ms_median" if stat_label.startswith("typical") else "e2e_ms_p95"
fig = go.Figure()
for s in L.strategy:
    b = B[B.strategy == s].set_index("bucket").reindex(buckets)
    col = D.COLORS.get(s, "#8f8e86")
    fig.add_trace(go.Bar(x=[BUCKET_LABEL[k] for k in buckets], y=b[stat], name=s, marker_color=col,
                         marker_line=dict(color="#0a0b0e", width=2), customdata=b[["n", "mean_nodes"]].values,
                         hovertemplate=s + "<br>%{x}<br>%{y:.3f} ms<br>n=%{customdata[0]} transactions · "
                                           "%{customdata[1]:.1f} neighbours<extra></extra>"))
fig.update_layout(barmode="group", yaxis_title=f"milliseconds, {stat_label}",
                  legend=dict(orientation="h", yanchor="bottom", y=1.02, x=0))
st.plotly_chart(D.style(fig, 420), width="stretch")
counts = ", ".join(f"{BUCKET_LABEL[k]} {env['bucket_counts'][k]}" for k in buckets if k in env["bucket_counts"])
st.caption(f"Source: {D.rel(D.P['lat_deg'])}; transactions per group: {counts}; a transaction counts "
           f"as a hub with {env['degree_p99']:.0f} or more links (top 1% of the test data).")

with st.expander("Full timing table"):
    t = L[["strategy", "e2e_ms_median", "e2e_ms_iqr", "e2e_ms_p95", "e2e_ms_mean", "e2e_ms_sd",
           "route_ms_median", "mean_nodes", "mean_edges"]].round(3)
    t.columns = ["strategy", "median ms", "IQR ms", "95th pct ms", "mean ms", "SD ms", "routing median ms",
                 "neighbours", "links"]
    st.dataframe(t, width="stretch", hide_index=True)
    st.caption(SRC + ".")

if D.P["lat_old"].exists():
    with st.expander("Earlier latency numbers in this project (and why they are not used)"):
        O = pd.read_csv(D.P["lat_old"])
        st.dataframe(O, width="stretch", hide_index=True)
        st.caption(f"Source: {D.rel(D.P['lat_old'])}. Every earlier latency file is flagged LOW reliability; the "
                   "reason is in the last column. Earlier files also disagree with each other.")
