"""Entry point: `streamlit run src/dashboard/app.py`.

Builds a grouped sidebar menu (Home / Fraud operations / Research) with st.navigation; the page content
lives in home.py and pages/*.py.
"""
import re
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

st.set_page_config(page_title="ACE-GNN · Fraud Detection", page_icon="🕵️", layout="wide")

from src.dashboard import theme  # noqa: E402
from src.dashboard.research.ui import RESEARCH_PAGES  # noqa: E402

FRAUD_OPS = [
    ("1_Live_Monitor", "Live Monitor", "📡"),
    ("2_Chain_Investigation", "Chain Investigation", "🔎"),
    ("3_Verification", "Verification Desk", "🗂️"),
    ("4_Transaction_Analysis", "Transaction X-Ray", "🩻"),
    ("5_Model_Benchmark", "Model Benchmark", "⚔️"),
]
RESEARCH_ICONS = ["⭐", "🧭", "📊", "📈", "🧱", "⏱️", "📋", "📝"]


def url(file):
    """'8_R3_Budget_Sweep' -> 'budget_sweep' (short, readable page URLs)."""
    return re.sub(r"^\d+_(R\d_)?", "", file).lower()


nav = st.navigation({
    "": [st.Page("home.py", title="Home", icon="🏠", default=True)],
    "Fraud operations": [st.Page(f"pages/{f}.py", title=t, icon=i, url_path=url(f)) for f, t, i in FRAUD_OPS],
    "Research study": [st.Page(f"pages/{f}.py", title=t, icon=i, url_path=url(f))
                       for (f, t, _), i in zip(RESEARCH_PAGES, RESEARCH_ICONS)],
}, expanded=True)
theme.brand()
nav.run()
