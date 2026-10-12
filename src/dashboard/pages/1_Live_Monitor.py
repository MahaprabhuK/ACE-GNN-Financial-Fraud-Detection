from pathlib import Path
import sys

import pandas as pd
import streamlit as st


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
    page_title="Live Monitor",
    page_icon="📡",
    layout="wide",
)

from src.dashboard import theme

theme.inject()

from src.dashboard.backend import get_prediction_service

from src.stream.generator import TransactionStream


graph, model, predict_fn = get_prediction_service()


# ============================================================
# HEADER
# ============================================================

# theme.brand() is drawn once by app.py (st.navigation entry point)

theme.header(
    kicker="LIVE MONITOR",
    title_html=(
        "The stream is <span class='agn-gradient-text'>watching.</span>"
    ),
    badge_html=theme.live_badge(),
)


# ============================================================
# STREAM STATE
# ============================================================

if "monitor_history" not in st.session_state:

    st.session_state.monitor_history = []


# ============================================================
# SIDEBAR CONTROLS
# ============================================================

st.sidebar.header("Stream Controls")

batch_size = st.sidebar.slider(
    "Transactions per batch",
    min_value=1,
    max_value=25,
    value=8,
)

fraud_bias = st.sidebar.slider(
    "Suspicious traffic share",
    min_value=0.0,
    max_value=1.0,
    value=0.35,
)

generate_button = st.sidebar.button(
    "⏵ Simulate incoming transactions",
    type="primary",
    width="stretch",
)

clear_button = st.sidebar.button(
    "⏹ Clear history",
    width="stretch",
)

if clear_button:

    st.session_state.monitor_history = []

    st.rerun()


# ============================================================
# GENERATION
# ============================================================

if generate_button:

    stream = TransactionStream(
        graph,
        fraud_bias=fraud_bias,
    )

    progress = st.progress(
        0.0,
        text="Receiving and analysing transactions...",
    )

    events = stream.generate_batch(batch_size)

    for index, event in enumerate(events):

        try:

            result = predict_fn(event["tx_id"])

            event["fraud_probability"] = result[
                "fraud_probability"
            ]

        except Exception:

            event["fraud_probability"] = None

        st.session_state.monitor_history.insert(
            0,
            event,
        )

        progress.progress((index + 1) / batch_size)

    progress.empty()


# ============================================================
# VITALS
# ============================================================

history = st.session_state.monitor_history

scored = [
    event
    for event in history
    if event["fraud_probability"] is not None
]

flagged_count = sum(
    1
    for event in scored
    if event["fraud_probability"] >= 0.5
)

total_amount = sum(
    event["amount_inr"]
    for event in history
)

avg_prob = (
    sum(e["fraud_probability"] for e in scored) / len(scored)
    if scored
    else 0.0
)

theme.section("session vitals")

theme.kpi_row([
    {
        "label": "Events received",
        "value": str(len(history)),
        "hint": "this session",
        "glow": "#22d3ee",
    },
    {
        "label": "Flagged",
        "value": str(flagged_count),
        "hint": "p ≥ 0.50 · needs review",
        "color": "#c62b23" if flagged_count else "#1d1d1f",
        "glow": "#f43f5e",
    },
    {
        "label": "Volume observed",
        "value": f"₹{total_amount:,.0f}",
        "hint": "cumulative amount",
        "glow": "#a78bfa",
    },
    {
        "label": "Avg fraud p",
        "value": f"{avg_prob:.3f}" if scored else "—",
        "hint": "engine confidence",
        "glow": "#34d399",
    },
])


# ============================================================
# FEED
# ============================================================

theme.section("incoming feed")

if not history:

    st.markdown(
        theme.empty_state(
            "📡",
            "Feed is silent",
            "Hit **Simulate incoming transactions** in the sidebar.",
        ),
        unsafe_allow_html=True,
    )

else:

    feed_rows = []

    for event in history[:40]:

        probability = event["fraud_probability"]

        if probability is None:

            risk_label, risk_color = "ERROR", "#6e6e73"

        elif probability >= 0.5:

            risk_label, risk_color = "HIGH", "#ff3b30"

        elif probability >= 0.30:

            risk_label, risk_color = "MEDIUM", "#ff9f0a"

        else:

            risk_label, risk_color = "LOW", "#30d158"

        feed_rows.append({
            "Time": event["received_at"].split(" ")[-1],
            "Tx ID": str(event["tx_id"]),
            "Holder": event["holder"].title(),
            "Bank / Branch": f"{event['bank'].title()} · {event['branch'].title()}",
            "City": event["city"].title(),
            "Amount": f"₹{event['amount_inr']:,.0f}",
            "Fraud p": (
                f"{probability:.4f}"
                if probability is not None
                else "—"
            ),
            "_risk": risk_label,
            "_color": risk_color,
        })

    cards = []

    for row in feed_rows:

        color = row["_color"]

        border_glow = (
            f"border-left:3px solid {color};"
        )

        pill_style = (
            f"padding:3px 10px;border-radius:999px;font-size:.68rem;"
            f"font-weight:700;color:{color};"
            f"background:{color}1c;border:1px solid {color}55;"
        )

        cards.append(f"""
<div class="agn-acct" style="{border_glow}">
  <div style="font-family:'IBM Plex Mono',monospace;font-size:.72rem;color:#6e6e73;">{row['Time']}</div>
  <div>
    <div class="agn-acct-name">{row['Holder']}
      <span style="{pill_style};margin-left:8px;">{row['_risk']}</span>
    </div>
    <div class="agn-acct-meta">{row['Bank / Branch']} · {row['City']} · tx {row['Tx ID']}</div>
  </div>
  <div class="agn-acct-right">
    <div class="agn-amt">{row['Amount']}</div>
    <div class="agn-mono">p&nbsp;&nbsp;{row['Fraud p']}</div>
  </div>
</div>
""")

    st.markdown(
        "<div style='display:flex;flex-direction:column;gap:10px;'>"
        + "".join(cards)
        + "</div>",
        unsafe_allow_html=True,
    )
