from pathlib import Path
import sys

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
    page_title="Verification Desk",
    page_icon="🗂️",
    layout="wide",
)

from src.dashboard import theme

theme.inject()

from src.investigation.report import (
    list_investigations,
    set_verification_status,
)


# ============================================================
# HEADER
# ============================================================

# theme.brand() is drawn once by app.py (st.navigation entry point)

theme.header(
    kicker="VERIFICATION DESK",
    title_html=(
        "Evidence in. <span class='agn-gradient-text'>Judgement out."
        "</span>"
    ),
)


# ============================================================
# CASE REGISTRY
# ============================================================

cases = list_investigations()

if not cases:

    st.markdown(
        theme.empty_state(
            "🗂️",
            "Registry is empty",
            "File a case from **Chain Investigation** first.",
        ),
        unsafe_allow_html=True,
    )

    st.stop()


status_filter = st.sidebar.selectbox(
    "Filter by status",
    ["ALL", "PENDING", "APPROVED", "REJECTED", "ESCALATED"],
)

if status_filter != "ALL":

    cases = [
        case
        for case in cases
        if case["status"] == status_filter
    ]

if not cases:

    st.warning(f"No cases with status {status_filter}.")

    st.stop()


status_colors = {
    "PENDING": "#ff9f0a",
    "APPROVED": "#30d158",
    "REJECTED": "#ff3b30",
    "ESCALATED": "#007aff",
}


def case_chip(case):

    color = status_colors.get(case["status"], "#6e6e73")

    return (
        f"<span style='padding:3px 10px;border-radius:999px;"
        f"font-size:.68rem;font-weight:700;color:{color};"
        f"background:{color}1c;border:1px solid {color}55;'>"
        f"{case['status']}</span>"
    )


selected_case_id = st.selectbox(
    "Case",
    [case["case_id"] for case in cases],
    format_func=lambda case_id: (
        f"{case_id}  ·  tx "
        + str(next(c['flagged_tx'] for c in cases if c['case_id'] == case_id))
    ),
)

selected = next(
    case
    for case in cases
    if case["case_id"] == selected_case_id
)


# ============================================================
# DOSSIER VIEW
# ============================================================

report_path = Path(selected["case_dir"]) / "report.md"

report_text = report_path.read_text(encoding="utf-8")

left_col, right_col = st.columns([2.1, 1])

with left_col:

    theme.section("evidence dossier")

    st.markdown(report_text)

with right_col:

    theme.section("case meta")

    prob = selected["fraud_probability"]

    theme.kpi_row([
        {
            "label": "Flagged tx",
            "value": str(selected["flagged_tx"]),
            "glow": "#f43f5e",
        },
    ])

    theme.kpi_row([
        {
            "label": "Fraud p",
            "value": f"{prob:.4f}",
            "color": "#c62b23" if prob >= 0.5 else "#1d1d1f",
            "glow": "#f43f5e" if prob >= 0.5 else "#22d3ee",
        },
        {
            "label": "Amount",
            "value": f"₹{selected['amount']:,.0f}",
            "glow": "#a78bfa",
        },
    ])

    st.markdown(
        f"<div style='margin-top:14px;'>Status &nbsp;{case_chip(selected)}</div>",
        unsafe_allow_html=True,
    )


# ============================================================
# DECISION WORKFLOW
# ============================================================

theme.section("officer decision")

if selected["status"] != "PENDING":

    st.warning(
        f"This case was already marked **{selected['status']}**. "
        "A new decision overwrites it."
    )

decision = st.radio(
    "Decision",
    ["APPROVE", "REJECT", "ESCALATE"],
    horizontal=True,
    captions=[
        "Cleared after review — transaction may proceed",
        "Blocked — confirmed / suspected fraud",
        "Forwarded to regional fraud cell / authorities",
    ],
)

officer_note = st.text_area(
    "Officer note",
    placeholder="Reasons and remarks recorded with this decision...",
)

if st.button("✍ Record decision", type="primary"):

    status_map = {
        "APPROVE": "APPROVED",
        "REJECT": "REJECTED",
        "ESCALATE": "ESCALATED",
    }

    set_verification_status(
        selected["case_dir"],
        status_map[decision],
        officer_note,
    )

    st.success(f"Decision recorded: **{status_map[decision]}**")

    st.rerun()
