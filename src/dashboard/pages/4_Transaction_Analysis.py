from pathlib import Path
import sys

import networkx as nx
import streamlit as st
import plotly.graph_objects as go


# ============================================================
# PROJECT PATH
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parents[3]

if str(PROJECT_ROOT) not in sys.path:

    sys.path.insert(0, str(PROJECT_ROOT))


# ============================================================
# PAGE CONFIGURATION + DESIGN SYSTEM
# ============================================================

st.set_page_config(
    page_title="Transaction X-Ray",
    page_icon="🔍",
    layout="wide",
)

from src.dashboard import theme

theme.inject()

from src.dashboard.backend import get_prediction_service

from src.ace.adaptive_context import extract_adaptive_subgraph


graph, model, predict_fn = get_prediction_service()


# ============================================================
# HEADER
# ============================================================

# theme.brand() is drawn once by app.py (st.navigation entry point)

theme.header(
    kicker="TRANSACTION X-RAY",
    title_html=(
        "One transaction. <span class='agn-gradient-text'>"
        "Full anatomy.</span>"
    ),
)


# ============================================================
# SIDEBAR
# ============================================================

st.sidebar.header("X-Ray Target")

transaction_input = st.sidebar.text_input(
    "Transaction ID",
    value=str(list(graph.nodes())[0]),
)

analyze_button = st.sidebar.button(
    "🩻 Run X-ray",
    type="primary",
    width="stretch",
)


# ============================================================
# TRANSACTION ID
# ============================================================

try:

    transaction_id = int(
        transaction_input.strip()
    )

except ValueError:

    st.error("Transaction ID must be a valid integer.")

    st.stop()


if not (analyze_button or transaction_id in graph):

    st.info(
        "Enter a transaction ID in the sidebar and hit "
        "**Run X-ray**."
    )

    st.stop()


if transaction_id not in graph:

    st.error(f"Transaction {transaction_id} does not exist in the graph.")

    st.stop()


with st.spinner("Scanning..."):

    node_attributes = graph.nodes[transaction_id]

    info = {
        "label": node_attributes.get("label", -1),
        "time_step": node_attributes.get("time_step", -1),
        "degree": graph.degree(transaction_id),
    }

    result = predict_fn(transaction_id)

    subgraph, complexity, hops = extract_adaptive_subgraph(
        graph,
        transaction_id,
        top_k=10,
    )


# ============================================================
# VERDICT
# ============================================================

prediction = result["prediction"]

fraud_probability = result["fraud_probability"]

if prediction == 1:

    verdict_text = "FRAUD"

    pill = theme.risk_pill("HIGH")

else:

    verdict_text = "LEGITIMATE"

    pill = (
        theme.risk_pill("MEDIUM")
        if fraud_probability >= 0.30
        else theme.risk_pill("LOW")
    )


theme.section("verdict")

verdict_col, pill_col = st.columns([2.6, 1])

with verdict_col:

    theme.kpi_row([
        {
            "label": "Transaction",
            "value": str(transaction_id),
            "hint": f"time step {info['time_step']} · degree {info['degree']}",
            "glow": "#22d3ee",
        },
        {
            "label": "Verdict",
            "value": verdict_text,
            "color": "#fda4af" if prediction == 1 else "#a7f3d0",
            "hint": "ACE-GNN classification",
            "glow": "#f43f5e" if prediction == 1 else "#34d399",
        },
        {
            "label": "Fraud probability",
            "value": f"{fraud_probability * 100:.2f}%",
            "hint": "softmax @ central node",
            "glow": "#a78bfa",
        },
    ])

with pill_col:

    st.markdown(
        f"<div style='display:flex;justify-content:center;margin-top:16px;'>"
        f"<div style='transform:rotate(-4deg);'>{pill}</div></div>",
        unsafe_allow_html=True,
    )


# ============================================================
# ADAPTIVE CONTEXT
# ============================================================

theme.section("adaptive context")

theme.kpi_row([
    {
        "label": "Complexity score",
        "value": f"{result['complexity']:.4f}",
        "hint": "0.6·degree + 0.3·density + 0.1·time",
        "glow": "#22d3ee",
    },
    {
        "label": "Hops selected",
        "value": str(result["hops"]),
        "hint": (
            "simple → 1 · moderate → 2 · complex → 3"
        ),
        "glow": "#34d399",
    },
    {
        "label": "Context nodes",
        "value": str(result["subgraph_nodes"]),
        "hint": "top-k neighbourhood",
        "glow": "#a78bfa",
    },
    {
        "label": "Context edges",
        "value": str(result["subgraph_edges"]),
        "hint": "internal money links",
        "glow": "#fbbf24",
    },
])

progress_fraction = min(
    result["complexity"] / 0.60,
    1.0,
)

st.markdown(
    theme.probability_meter(progress_fraction),
    unsafe_allow_html=True,
)


# ============================================================
# CONTEXT GRAPH
# ============================================================

theme.section("the context the model saw")

if subgraph.number_of_nodes() > 0:

    pos = nx.spring_layout(
        subgraph,
        seed=42,
    )

    edge_x = []
    edge_y = []

    for source_node, target_node in subgraph.edges():

        x0, y0 = pos[source_node]
        x1, y1 = pos[target_node]

        edge_x.extend([x0, x1, None])
        edge_y.extend([y0, y1, None])

    figure = go.Figure()

    figure.add_trace(
        go.Scatter(
            x=edge_x,
            y=edge_y,
            mode="lines",
            line=dict(width=1, color="rgba(255,255,255,0.35)"),
            hoverinfo="none",
        )
    )

    node_x = []
    node_y = []
    node_text = []
    node_size = []
    node_color = []

    for node in subgraph.nodes():

        x, y = pos[node]

        node_x.append(x)
        node_y.append(y)
        node_text.append(str(node))

        is_central = node == transaction_id

        node_label = graph.nodes[node].get("label", -1)

        if is_central:
            node_size.append(30)
            node_color.append("#ff3b30")
        elif node_label == 1:
            node_size.append(18)
            node_color.append("#ff9f0a")
        else:
            node_size.append(15)
            node_color.append("#007aff")

    figure.add_trace(
        go.Scatter(
            x=node_x,
            y=node_y,
            mode="markers+text",
            text=node_text,
            textposition="top center",
            textfont=dict(
                family="'IBM Plex Mono', monospace",
                size=10,
                color="#94a3b8",
            ),
            marker=dict(
                size=node_size,
                color=node_color,
                line=dict(width=1, color="#ffffff"),
            ),
            hovertext=[
                f"tx {node}<br>degree {subgraph.degree(node)}"
                for node in subgraph.nodes()
            ],
            hoverinfo="text",
        )
    )

    figure.update_layout(
        height=540,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
    )
    # positions are a layout, not data: hide the axes
    figure.update_xaxes(visible=False)
    figure.update_yaxes(visible=False)

    st.plotly_chart(
        figure,
        width="stretch",
    )

    st.markdown(
        """
<div style="display:flex;gap:22px;font-size:.76rem;color:#6e6e73;">
  <span><span style="color:#ff3b30;">●</span>&nbsp; under examination</span>
  <span><span style="color:#ff9f0a;">●</span>&nbsp; known illicit neighbour</span>
  <span><span style="color:#007aff;">●</span>&nbsp; neighbour</span>
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# INTERPRETATION
# ============================================================

theme.section("interpretation")

interpretations = {
    1: (
        "Low structural complexity — ACE kept the lens tight at "
        "<b>1 hop</b>. The verdict rests on immediate neighbours only."
    ),
    2: (
        "Moderate complexity — ACE widened to <b>2 hops</b> to capture "
        "second-order flow before deciding."
    ),
    3: (
        "High complexity — this neighbourhood is tangled. ACE pushed "
        "to <b>3 hops</b>, giving the GNN the widest evidence window."
    ),
}

st.markdown(
    f"""
<div class="agn-card agn-card-violet">
  <div class="agn-card-title">Why this context?</div>
  <div class="agn-card-text">{interpretations[hops]}</div>
</div>
""",
    unsafe_allow_html=True,
)
