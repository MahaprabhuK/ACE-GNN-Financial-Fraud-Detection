import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import networkx as nx
import numpy as np
import plotly.graph_objects as go
import streamlit as st
import torch

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Try it: one transaction", "Pick a transaction from the test data. ACE scores how connected it is and "
         "picks how far to look (1, 2 or 3 hops). Below you see all three neighbourhoods and the fraud probability "
         "each model gives.")
ui.sidebar(metric=False)
ui.missing("thresholds", "scores", "meta")
ui.how_to_read(
    "1. Choose a transaction, or press a button for a random one with **few links** (leaf), **some links** (mid) or "
    "**many links** (hub).\n"
    "2. The gauge shows ACE's score **C(v)**: well-connected transactions score low and get a small 1-hop "
    "neighbourhood; isolated ones score high and get 2 or 3 hops.\n"
    "3. The three graphs show the 1-, 2- and 3-hop neighbourhoods (the transaction being judged is the large "
    "blue dot); the one ACE picked is marked. Under each graph is the fraud probability from a model trained on "
    "that depth.")


@st.cache_resource(show_spinner="Loading Elliptic graph…")
def load():
    from src.evaluation.run_phase3a_multiseed import load_data
    tx, G, labels, X, tri, vai, tei, _, n2i = load_data()
    return G, X, n2i


@st.cache_resource
def models():
    from focused_common import SAGE
    out = {}
    for name in ["fixed1", "fixed2", "fixed3", "ace_default"]:
        f = D.FOC / "ckpt" / f"{name}_s42.pt"
        if f.exists():
            m = SAGE(2)
            m.load_state_dict(torch.load(f, map_location="cpu"))
            m.eval()
            out[name] = m
    return out


from src.ace.temporal_adaptive_context_corrected import extract_corrected_adaptive_subgraph  # noqa: E402
from src.evaluation.run_phase3a_multiseed import extract_fixed_temporal_subgraph, subgraph_to_pyg  # noqa: E402

R = D.routing_frame()
test = R[R.split == "test"].reset_index(drop=True)
thr = D.thresholds()["default"]["ace"]
T1, T2 = thr["t1"], thr["t2"]
p50, p99 = np.percentile(test.degree, [50, 99])
groups = {"leaf": test[test.degree <= 1], "mid": test[(test.degree >= p50) & (test.degree < p99)],
          "hub": test[test.degree >= p99]}

if "r1_tx" not in st.session_state:
    st.session_state.r1_tx = int(test.txId.iloc[0])
c = st.columns([3, 1, 1, 1])
for col, g in zip(c[1:], ["leaf", "mid", "hub"]):
    if col.button(f"Random {g}", width="stretch", help={"leaf": "only one link", "mid": "a typical number of links",
                                                          "hub": "among the 1% most connected"}[g]):
        st.session_state.r1_tx = int(groups[g].txId.sample(1).iloc[0])
ids = test.txId.tolist()
tx = c[0].selectbox("Test transaction (txId)", ids, index=ids.index(st.session_state.r1_tx))
st.session_state.r1_tx = int(tx)

G, X, n2i = load()
row = test[test.txId == tx].iloc[0]
sub_ace, C, hop = extract_corrected_adaptive_subgraph(G, int(tx), t1=T1, t2=T2, top_k=10)

k = st.columns(5)
k[0].metric("Links (degree)", int(row.degree), help="Payments into and out of this transaction")
k[1].metric("Neighbour density", f"{row.density:.3f}", help="How interlinked its direct neighbours are (0 to 1)")
k[2].metric("ACE score C(v)", f"{C:.3f}", help="Low = well connected → shallow; high = isolated → deeper")
k[3].metric("ACE picks", f"{hop} hop" + ("s" if hop > 1 else ""))
k[4].metric("True label", {1: "fraud (illicit)", 0: "legitimate"}[int(row.label)])

gauge = go.Figure(go.Indicator(
    mode="gauge+number", value=C, number=dict(valueformat=".3f"),
    gauge=dict(axis=dict(range=[0, 1]), bar=dict(color=D.COLORS["ACE"]),
               steps=[dict(range=[0, T1], color="rgba(255,255,255,0.06)"),
                      dict(range=[T1, T2], color="rgba(255,255,255,0.14)"),
                      dict(range=[T2, 1], color="rgba(255,255,255,0.24)")],
               threshold=dict(line=dict(color=D.TEXT, width=3), value=C))))
gauge.add_annotation(text=f"1 hop if C < T1 = {T1:.2f} · 2 hops if C < T2 = {T2:.2f} · else 3 hops",
                     x=0.5, y=-0.05, showarrow=False, font=dict(size=15, color=D.TEXT2))
st.plotly_chart(D.style(gauge, 260), width="stretch")
st.caption(f"Source: {D.rel(D.P['thresholds'])} (default ACE thresholds), n=1 transaction (routing is deterministic, "
           "no seeds); score from calculate_corrected_complexity on the full graph.")


def draw(sub, target):
    pos = nx.spring_layout(sub.to_undirected(), seed=0)
    ex, ey = [], []
    for u, v in sub.edges():
        ex += [pos[u][0], pos[v][0], None]
        ey += [pos[u][1], pos[v][1], None]
    fig = go.Figure(go.Scatter(x=ex, y=ey, mode="lines", line=dict(color="rgba(255,255,255,0.35)", width=2),
                               hoverinfo="skip"))
    nodes = list(sub.nodes())
    fig.add_trace(go.Scatter(
        x=[pos[n][0] for n in nodes], y=[pos[n][1] for n in nodes], mode="markers",
        marker=dict(size=[20 if n == target else 12 for n in nodes],
                    color=[D.COLORS["ACE"] if n == target else D.TEXT2 for n in nodes],
                    line=dict(color="#0a0b0e", width=2)),
        text=[f"txId {n}<br>degree {G.degree(n)}" for n in nodes], hoverinfo="text"))
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    fig.update_layout(showlegend=False)
    return D.style(fig, 320)


M = models()
cols = st.columns(3)
for h, col in zip([1, 2, 3], cols):
    sub = extract_fixed_temporal_subgraph(G, int(tx), hops=h, top_k=10)
    d = subgraph_to_pyg(sub, int(tx), n2i, X)
    with col:
        chosen = h == hop
        st.markdown(f"#### {h}-hop context")
        st.markdown("**✓ ACE's choice**" if chosen else "&nbsp;", unsafe_allow_html=True)
        st.plotly_chart(draw(sub, int(tx)), width="stretch", key=f"g{h}")
        st.markdown(f"**{sub.number_of_nodes()} nodes · {sub.number_of_edges()} edges**")
        name = f"fixed{h}"
        if name in M:
            with torch.no_grad():
                p = torch.softmax(M[name](d.x, d.edge_index)[int(d.central_index)], 0)[1].item()
            st.markdown(f"P(illicit), Fixed-{h} model: **{p:.3f}**")
        else:
            st.markdown(f"Fixed-{h} checkpoint not trained yet.")
if "ace_default" in M:
    d = subgraph_to_pyg(sub_ace, int(tx), n2i, X)
    with torch.no_grad():
        p = torch.softmax(M["ace_default"](d.x, d.edge_index)[int(d.central_index)], 0)[1].item()
    st.markdown(f"P(illicit), ACE model on ACE's {hop}-hop context: **{p:.3f}**")
st.caption(f"Source: models {D.rel(D.FOC / 'ckpt')}/<config>_s42.pt (GraphSAGE, 2 layers), n=1 seed (42). "
           "Contexts: top-10 neighbours by degree within the radius, same time step only.")
