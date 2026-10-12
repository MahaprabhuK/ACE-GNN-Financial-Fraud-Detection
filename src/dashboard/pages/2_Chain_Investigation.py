from pathlib import Path
import sys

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
    page_title="Chain Investigation",
    page_icon="🔎",
    layout="wide",
)

from src.dashboard import theme

theme.inject()

from src.dashboard.backend import (
    get_prediction_service,
    get_illicit_sample,
)

from src.investigation.chain_tracer import investigate_transaction

from src.investigation.report import (
    save_investigation,
    classify_risk,
)


graph, model, predict_fn = get_prediction_service()


# ============================================================
# HEADER
# ============================================================

# theme.brand() is drawn once by app.py (st.navigation entry point)

theme.header(
    kicker="CHAIN INVESTIGATION",
    title_html=(
        "Every rupee leaves a <span class='agn-gradient-text'>trail."
        "</span>"
    ),
)


# ============================================================
# SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("Investigation Target")

sample = get_illicit_sample(graph)

target_input = st.sidebar.text_input(
    "Transaction ID",
    value=str(sample[0]) if sample else "",
)

investigate_button = st.sidebar.button(
    "🚀 Run investigation",
    type="primary",
    width="stretch",
)

max_depth = st.sidebar.slider(
    "Trace depth (hops)",
    1,
    3,
    2,
)

top_legs = st.sidebar.slider(
    "Money-flow legs to report",
    1,
    5,
    2,
)


# ============================================================
# NEON INDIA MAP
# ============================================================

def render_india_map(chain):

    figure = go.Figure()

    root = chain["root"]

    flagged = chain["flagged"]

    # ----------------------------------------------------
    # Flow lines
    # ----------------------------------------------------

    for leg_index, leg in enumerate(chain["legs"], 1):

        route = [root, flagged] + leg["nodes"]

        figure.add_trace(
            go.Scattergeo(
                lat=[point["latitude"] for point in route],
                lon=[point["longitude"] for point in route],
                mode="lines",
                line=dict(width=2, color="rgba(255,59,48,0.65)"),
                hoverinfo="none",
                showlegend=False,
            )
        )

    # ----------------------------------------------------
    # Hop markers
    # ----------------------------------------------------

    def add_marker(record, symbol, color, size, label):

        figure.add_trace(
            go.Scattergeo(
                lat=[record["latitude"]],
                lon=[record["longitude"]],
                mode="markers+text",
                text=[label],
                textposition="bottom center",
                textfont=dict(
                    family="'IBM Plex Mono', monospace",
                    size=10,
                    color="#6e6e73",
                ),
                hovertext=(
                    f"<b>{record['holder'].title()}</b><br>"
                    f"{record['bank'].title()}<br>"
                    f"{record['branch'].title()} · {record['ifsc']}<br>"
                    f"{record['city'].title()}, {record['state'].title()}<br>"
                    f"₹{record['amount_inr']:,.0f} · p {record['fraud_probability']:.3f}"
                ),
                hoverinfo="text",
                marker=dict(
                    size=size,
                    symbol=symbol,
                    color=color,
                    opacity=0.95,
                    line=dict(width=1, color="#ffffff"),
                ),
                showlegend=False,
            )
        )

    add_marker(root, "circle", "#007aff", 16, "ROOT")

    add_marker(flagged, "star", "#ff3b30", 26, "FLAGGED")

    for leg in chain["legs"]:

        for position, record in enumerate(leg["nodes"], 1):

            if record["is_flagged"]:

                continue

            is_end = position == len(leg["nodes"])

            suspicious = record["fraud_probability"] >= 0.5

            if is_end:

                symbol, color, size = "diamond", "#0056b3", 15

            elif suspicious:

                symbol, color, size = "circle", "#ff9f0a", 13

            else:

                symbol, color, size = "circle", "#a1a1a6", 11

            add_marker(
                record,
                symbol,
                color,
                size,
                f"L{leg['leg_number']}-{position}",
            )

    figure.update_layout(
        height=600,
        margin=dict(l=0, r=0, t=24, b=0),
        paper_bgcolor="rgba(245,245,247,0.5)",
        geo=dict(
            bgcolor="rgba(0,0,0,0)",
            projection_type="mercator",
            lataxis=dict(range=[6.5, 36.5]),
            lonaxis=dict(range=[67.5, 97.5]),
            showland=True,
            landcolor="#ececf0",
            showocean=False,
            showcountries=True,
            countrycolor="#d2d2d7",
            showcoastlines=True,
            coastlinecolor="#c7c7cc",
            showlakes=True,
            lakecolor="#ffffff",
            showframe=False,
        ),
    )

    st.plotly_chart(
        figure,
        width="stretch",
    )


# ============================================================
# FLOW TIMELINE FOR A LEG
# ============================================================

def leg_timeline(leg):

    blocks = []

    count = len(leg["nodes"])

    for position, record in enumerate(leg["nodes"], 1):

        role = "END" if position == count else "HOP"

        if record["is_flagged"]:

            role = "FLAGGED"

        blocks.append(
            theme.account_card(record, role)
        )

        if position < count:

            next_city = leg["nodes"][position]["city"].title()

            blocks.append(f"""
<div style="display:flex;align-items:center;gap:10px;padding:6px 0 6px 26px;color:#6e6e73;font-size:.78rem;">
  <span style="font-size:1rem;">↓</span>
  <span>flows to <b style="color:#1d1d1f;">{next_city}</b></span>
</div>
""")

    return "".join(blocks)


# ============================================================
# RUN INVESTIGATION
# ============================================================

chain = None

if investigate_button:

    try:

        tx_id = int(target_input.strip())

    except ValueError:

        st.error("Transaction ID must be a valid integer.")

        st.stop()

    if tx_id not in graph:

        st.error(f"Transaction {tx_id} does not exist in the graph.")

        st.stop()

    with st.spinner("Walking the money trail..."):

        chain = investigate_transaction(
            graph,
            model,
            predict_fn,
            tx_id,
            max_depth=max_depth,
            top_legs=top_legs,
        )

else:

    st.info(
        "Type a transaction ID in the sidebar → **Run investigation**."
    )


# ============================================================
# CASE DOSSIER
# ============================================================

if chain is not None:

    flagged = chain["flagged"]

    root = chain["root"]

    summary = chain["summary"]

    risk = classify_risk(
        flagged["fraud_probability"],
        chain["risk_threshold"],
    )

    # ----------------------------------------------------
    # Verdict strip
    # ----------------------------------------------------

    theme.section("case verdict")

    verdict_col, spacer_col = st.columns([2.3, 1])

    with verdict_col:

        theme.kpi_row([
            {
                "label": "Flagged transaction",
                "value": str(chain["flagged_tx"]),
                "hint": f"{flagged['holder'].title()} · {flagged['city'].title()}",
                "glow": "#f43f5e",
            },
            {
                "label": "Fraud probability",
                "value": f"{flagged['fraud_probability']:.4f}",
                "hint": "engine confidence",
                "color": "#fda4af",
                "glow": "#f43f5e",
            },
            {
                "label": "Amount involved",
                "value": f"₹{summary['total_amount_inr']:,.0f}",
                "hint": f"{summary['transactions_examined']} tx examined",
                "glow": "#a78bfa",
            },
        ])

    with spacer_col:

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)

        pill = {
            "HIGH": theme.risk_pill("HIGH"),
            "MEDIUM": theme.risk_pill("MEDIUM"),
            "LOW": theme.risk_pill("LOW"),
        }[risk]

        st.markdown(
            f"<div style='display:flex;justify-content:center;margin-top:18px;'>"
            f"<div style='transform:rotate(-4deg);'>{pill}</div></div>",
            unsafe_allow_html=True,
        )

    # ----------------------------------------------------
    # Map
    # ----------------------------------------------------

    theme.section("the route on the map")

    render_india_map(chain)

    legend = """
<div style="display:flex;gap:22px;flex-wrap:wrap;margin:4px 0 8px;font-size:.76rem;color:#6e6e73;">
  <span><span style="color:#007aff;">●</span>&nbsp; origin</span>
  <span><span style="color:#ff3b30;">★</span>&nbsp; flagged</span>
  <span><span style="color:#ff9f0a;">●</span>&nbsp; suspicious hop</span>
  <span><span style="color:#a1a1a6;">●</span>&nbsp; hop</span>
  <span><span style="color:#0056b3;">◆</span>&nbsp; end account</span>
</div>
"""

    st.markdown(legend, unsafe_allow_html=True)

    # ----------------------------------------------------
    # Origin dossier card
    # ----------------------------------------------------

    theme.section("origin account")

    st.markdown(
        theme.account_card(root, "ROOT"),
        unsafe_allow_html=True,
    )

    # ----------------------------------------------------
    # Legs
    # ----------------------------------------------------

    theme.section("money-flow legs")

    for leg in chain["legs"]:

        end_record = leg["nodes"][-1]

        header = (
            f"**Leg {leg['leg_number']}** — {leg['hops']} hop(s) — "
            f"ends at {end_record['branch'].title()}"
            f", {end_record['city'].title()} "
            f"(`{end_record['ifsc']}`)"
        )

        with st.expander(header, expanded=(leg["leg_number"] == 1)):

            st.markdown(
                leg_timeline(leg),
                unsafe_allow_html=True,
            )

    # ----------------------------------------------------
    # Save case
    # ----------------------------------------------------

    save_col, note_col = st.columns([1, 2])

    with save_col:

        if st.button("🗂 File this case", type="primary"):

            saved = save_investigation(chain)

            st.success(
                "Case filed → "
                f"`{Path(saved['report_path']).parent.name}`"
            )
