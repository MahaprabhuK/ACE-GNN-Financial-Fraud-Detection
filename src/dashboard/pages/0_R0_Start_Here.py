import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[3]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from src.dashboard.research import data as D
from src.dashboard.research import ui

ui.setup("Start here", "A fraud model judges each transaction by looking at the transactions around it. ACE decides "
         "how far to look (1, 2 or 3 hops) for each transaction. This study tests whether that decision helps.")
ui.missing("budget_seed", "thresholds")

st.markdown("#### The answers")
answers = D.headline_answers()
cols = st.columns(2)
for i, a in enumerate(answers):
    with cols[i % 2]:
        ui.answer(a["question"], a["short"], a["detail"], a["tone"])

st.markdown("#### How the study was run")
df = D.budget_df()
n_seeds, n_cfg = df.seed.nunique(), df.config.nunique()
st.markdown(
    f"1. **Same data, same model, same training** for every strategy: the Elliptic Bitcoin transaction graph, "
    f"a GraphSAGE network, trained on early time steps and tested once on later ones.\n"
    f"2. **{n_cfg} setups**, each trained **{n_seeds} times** with different random starts, so luck averages out.\n"
    "3. **Fair comparison:** ACE is compared with random routing that uses exactly the same mix of 1-, 2- and "
    "3-hop neighbourhoods. If ACE's score matters, ACE should win.\n"
    "4. A result is called **significant** only if it holds up after correcting for the number of comparisons.")

ui.glossary()

st.markdown("#### Explore the details")
cols = st.columns(3)
for i, (f, title, desc) in enumerate(ui.RESEARCH_PAGES[1:]):
    with cols[i % 3]:
        with st.container(border=True):
            st.markdown(f"**{title}**  \n{desc}")
            try:
                st.page_link(f"pages/{f}.py", label="Open →")
            except Exception:   # page registry absent when this file runs on its own (tests)
                pass
st.caption(f"Source: every number on this page is computed when the page loads from {D.rel(D.P['budget_seed'])}, "
           f"{D.rel(D.P['depth_seed'])} and {D.rel(D.P['lat'])}, n={n_seeds} seeds.")
