import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Findings & limits", "What the results support, in full, and what this study did not test. Generated "
         "from the result files when the page loads; only the list of limitations is written by hand.")
ui.sidebar(metric=False)

ui.theme.section("IN SHORT")
for a in D.headline_answers():
    st.markdown(f"- **{a['question']}** {a['short']}. {a['detail']}")

for head, sentences in D.findings():
    ui.theme.section(head.upper())
    for s in sentences:
        st.markdown(f"- {s}")
st.caption("Sources: " + ", ".join(D.rel(D.P[k]) for k in ["budget_seed", "depth_seed", "lat", "lat_deg"]
                                   if D.P[k].exists()) + ", results/v2/e2_summary.csv")
