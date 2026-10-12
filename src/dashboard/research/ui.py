"""Shared page chrome for the Research pages: page config, header, short-answer box, sidebar options."""
import html

import streamlit as st

from src.dashboard import theme
from src.dashboard.research import data as D

# (file, navigation title, one-line description) — used by app.py navigation and the home-page cards
RESEARCH_PAGES = [
    ("0_R0_Start_Here", "Start here: the answers", "The study's questions and answers on one page"),
    ("6_R1_How_ACE_Routes", "Try it: one transaction", "See how ACE picks a neighbourhood for a real transaction"),
    ("7_R2_Routing_Behaviour", "Which depth ACE picks", "How often ACE chooses 1, 2 or 3 hops, and why"),
    ("8_R3_Budget_Sweep", "ACE vs random routing", "Accuracy against neighbourhood size for each strategy"),
    ("9_R4_Depth_Matched_Layers", "Layers vs hops", "What changes when the model gets more layers"),
    ("10_R5_Cost_and_Latency", "Speed", "Time per prediction, split into its steps"),
    ("11_R6_Head_to_Head", "All comparisons", "Every configuration against ACE, with per-run values"),
    ("12_R7_Findings", "Findings & limits", "Everything the results support, and what they do not"),
]

_CSS = """<style>
.stMarkdown p, .stCaption {font-size: 1.02rem;}
[data-testid='stMetricValue'] {font-size: 1.9rem;}
.rs-answer {border:1px solid rgba(255,255,255,.14); border-left:6px solid var(--tone); border-radius:10px;
  background:#12141c; padding:18px 22px; margin:6px 0 14px;}
.rs-answer-q {font-size:.78rem; letter-spacing:.16em; text-transform:uppercase; color:#94a3b8; font-weight:700;}
.rs-answer-a {font-family:'Oswald',sans-serif; font-size:1.7rem; color:#f8fafc; margin:4px 0 6px; line-height:1.2;}
.rs-answer-d {color:#cbd5e1; font-size:1.02rem; line-height:1.55;}
</style>"""

# accent colour of the answer box; the answer text itself always states the result in words
TONES = {"good": "#34d399", "bad": "#f87171", "neutral": "#94a3b8"}


def setup(title, subtitle):
    st.set_page_config(page_title=f"ACE Research · {title}", page_icon="🧪", layout="wide")
    theme.inject()
    st.markdown(_CSS, unsafe_allow_html=True)
    theme.header("RESEARCH · DOES SMART ROUTING HELP?", html.escape(title), html.escape(subtitle))


def answer(question, short, detail, tone="neutral"):
    """Big plain-language answer box. tone: good / bad / neutral (label text is always shown with the colour)."""
    col = TONES.get(tone, TONES["neutral"])
    st.markdown(
        f'<div class="rs-answer" style="--tone:{col}"><div class="rs-answer-q">{html.escape(question)}</div>'
        f'<div class="rs-answer-a">{html.escape(short)}</div>'
        f'<div class="rs-answer-d">{html.escape(detail)}</div></div>',
        unsafe_allow_html=True)


def answer_for(page):
    """Show the headline answer(s) that belong to a page, if the results exist."""
    for a in D.headline_answers():
        if a["page"] == page:
            answer(a["question"], a["short"], a["detail"], a["tone"])


def how_to_read(markdown_text):
    with st.expander("How to read this page", expanded=False):
        st.markdown(markdown_text)


def glossary():
    base = ""
    if D.exists("meta"):
        import numpy as np
        m = np.load(D.P["meta"])
        y = m["y"][m["ts"] > 40]
        base = f" A model that guessed at random would score about {y.mean():.2f}, the share of fraud in the test data."
    with st.expander("Words used on these pages"):
        st.markdown(
            "- **Transaction graph**: Bitcoin transactions (Elliptic dataset) linked by payments.\n"
            "- **Neighbourhood / context**: the nearby transactions the model looks at to judge one transaction. "
            "*1 hop* = direct neighbours, *2 hops* = neighbours of neighbours, and so on (at most 10 are kept).\n"
            "- **ACE**: picks 1, 2 or 3 hops per transaction from a simple score based on how connected it is.\n"
            "- **Random routing (Random-Matched)**: picks the depth at random, in the same proportions as ACE. "
            "If ACE's score matters, ACE should beat this.\n"
            "- **Inverse-ACE**: ACE's rule turned upside down; a check that the score's direction matters.\n"
            "- **Fixed-1/2/3**: every transaction gets the same depth.\n"
            "- **PR-AUC**: how well the model ranks fraudulent transactions above legitimate ones "
            f"(higher is better).{base} **ROC-AUC** and **Macro-F1** are other accuracy scores.\n"
            "- **Run / seed**: each setup was trained 10 times with different random starts; results are averages.\n"
            "- **Significant**: the difference is too consistent across the 10 runs to be chance, after correcting "
            "for the number of comparisons (paired t-test, Holm correction).")


def sidebar(metric=True, seeds_from=None):
    """Chart options. Returns (backbone, metric, seeds or None)."""
    backbone = "GraphSAGE (2-layer)"
    m, seeds = "pr_auc", None
    with st.sidebar:
        if metric or seeds_from is not None:
            st.markdown("### Chart options")
        if metric:
            m = st.selectbox("Accuracy measure", list(D.METRIC_NAMES), format_func=D.METRIC_NAMES.get,
                             help="PR-AUC is the main measure for rare fraud cases.")
        if seeds_from is not None and D.P[seeds_from].exists():
            import pandas as pd
            all_seeds = sorted(pd.read_csv(D.P[seeds_from]).seed.unique().tolist())
            with st.expander("Advanced: model and runs"):
                st.selectbox("Model (backbone)", [backbone], disabled=True,
                             help="Only GraphSAGE was trained in this study.")
                seeds = st.multiselect("Training runs (seeds)", all_seeds, default=all_seeds)
    return backbone, m, seeds


def missing(*keys):
    miss = [D.rel(D.P[k]) for k in keys if not D.P[k].exists()]
    if miss:
        st.warning("Results not available yet: " + ", ".join(miss) +
                   ". Run the focused experiments (see FOCUSED_RESULTS.md).")
        st.stop()
