import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Which depth ACE picks", "How often ACE gives a transaction 1, 2 or 3 hops, and what really decides it. "
         "Short version: mostly the number of links a transaction has.")
ui.sidebar(metric=False)
ui.missing("thresholds", "scores", "meta")
ui.how_to_read(
    "- **First chart:** how ACE's score C(v) is spread over all labelled transactions. The dashed lines are the "
    "two cut-offs: below T1 → 1 hop, between T1 and T2 → 2 hops, above T2 → 3 hops. Most transactions sit on a "
    "few exact values, which is why ACE can only be tuned to a few neighbourhood sizes.\n"
    "- **Second row:** the share of 1-, 2- and 3-hop choices in the training, validation and test data, and in "
    "each test time step.\n"
    "- **Last chart:** score against number of links. Each colour is ACE's choice; colours separate cleanly by "
    "number of links, so the routing behaves almost like a rule on links alone.")

R = D.routing_frame()
thr = D.thresholds()["default"]["ace"]
T1, T2 = thr["t1"], thr["t2"]
R["hop"] = D.route_hops(R.C.values, T1, T2)
SRC = f"{D.rel(D.P['scores'])} + {D.rel(D.P['meta'])}; thresholds {D.rel(D.P['thresholds'])}"
SPLIT_COLORS = {"train": "#3987e5", "val": "#d95926", "test": "#199e70"}
HOP_COLORS = {1: "#c3c2b7", 2: "#d95926", 3: "#3987e5"}

ui.theme.section("HOW ACE'S SCORE IS SPREAD")
fig = go.Figure()
for s in ["train", "val", "test"]:
    fig.add_trace(go.Histogram(x=R.C[R.split == s], name=s, histnorm="probability", nbinsx=60,
                               marker_color=SPLIT_COLORS[s], opacity=0.75))
for t, n in [(T1, "T1"), (T2, "T2")]:
    fig.add_vline(x=t, line=dict(color=D.TEXT, dash="dash", width=2),
                  annotation=dict(text=f"{n} = {t:.2f}", font=dict(color=D.TEXT, size=15)))
fig.update_layout(barmode="overlay", xaxis_title="ACE score C(v)", yaxis_title="share of transactions",
                  yaxis_tickformat=".0%", legend=dict(title="data split"))
st.plotly_chart(D.style(fig), width="stretch")
top = R.C.round(6).value_counts(normalize=True).head(3)
st.markdown("Most common score values: " + "; ".join(f"C = {c:.2f} for {s:.1%} of labelled nodes"
                                                       for c, s in top.items()) + ".")
st.caption(f"Source: {SRC}. n = {len(R):,} labelled transactions (no seeds: routing is deterministic).")

ui.theme.section("HOW OFTEN EACH DEPTH IS PICKED")
a, b = st.columns(2)
shares = R.groupby("split").hop.value_counts(normalize=True).unstack().reindex(["train", "val", "test"])
fig = go.Figure([go.Bar(x=shares.index, y=shares[h], name=f"{h} hop", marker_color=HOP_COLORS[h],
                        marker_line=dict(color="#0a0b0e", width=2)) for h in (1, 2, 3)])
fig.update_layout(barmode="stack", yaxis_title="share", yaxis_tickformat=".0%")
a.plotly_chart(D.style(fig, 380), width="stretch")
ts = R[R.split == "test"].groupby("time_step").hop.value_counts(normalize=True).unstack().fillna(0)
fig = go.Figure([go.Bar(x=ts.index, y=ts[h], name=f"{h} hop", marker_color=HOP_COLORS[h],
                        marker_line=dict(color="#0a0b0e", width=2)) for h in (1, 2, 3)])
fig.update_layout(barmode="stack", xaxis_title="test time step", yaxis_tickformat=".0%")
b.plotly_chart(D.style(fig, 380), width="stretch")
st.caption(f"Source: {SRC}. Default thresholds T1 = {T1:.2f}, T2 = {T2:.2f}.")

ui.theme.section("DOES THE NUMBER OF LINKS DECIDE IT?")
rng = np.random.default_rng(0)
S = R.sample(min(8000, len(R)), random_state=0)
fig = go.Figure()
for h in (1, 2, 3):
    s = S[S.hop == h]
    fig.add_trace(go.Scattergl(x=s.degree + rng.uniform(-0.25, 0.25, len(s)), y=s.C, mode="markers",
                               name=f"{h} hop", marker=dict(size=8, color=HOP_COLORS[h], opacity=0.6,
                                                            line=dict(color="#0a0b0e", width=1))))
fig.update_layout(xaxis_title="number of links (degree; dots spread slightly so they don't overlap)",
                  yaxis_title="ACE score C(v)", xaxis_range=[-0.5, 25], legend=dict(title="ACE picks"))
st.plotly_chart(D.style(fig), width="stretch")
pure = (R.groupby("degree").hop.nunique() == 1)
share_pure = R.degree.isin(pure[pure].index).mean()
st.markdown(f"**{share_pure:.1%}** of labelled transactions have a number of links at which every transaction gets "
            "the same depth, so for them only the number of links matters (the density part of the score never "
            "changes the choice).")
st.caption(f"Source: {SRC}. Scatter shows a random sample of {len(S):,} nodes; the statement above uses all {len(R):,}.")
