"""Home page (run through st.navigation in app.py)."""
import base64
import sys
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.dashboard import theme  # noqa: E402
from src.dashboard.research.ui import RESEARCH_PAGES  # noqa: E402

theme.inject()


def get_base64_img(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode()


hero_img_path = Path("C:/Users/Mahaprabhu K/.gemini/antigravity-ide/brain/0bf5f55a-5f1e-4852-84c4-79ee969de724/detective_investigation_banner_1787986775414.jpg")

# ============================================================
# HERO
# ============================================================
col_hero_left, col_hero_right = st.columns([1.3, 1.1])

with col_hero_left:
    st.markdown(
        '<div style="padding: 20px 10px 10px 0;">'
        '<div class="agn-hero-kicker">FINANCIAL FRAUD INTELLIGENCE</div>'
        '<h1 class="agn-hero-title" style="font-size: clamp(2.6rem, 4.6vw, 3.9rem); line-height: 0.98; margin-bottom: 18px;">'
        'FEEL LIKE<br>A REAL<br><span style="color:#ffffff;">FINANCIAL DETECTIVE</span></h1>'
        '<p style="color: #94a3b8; font-size: 1.05rem; line-height: 1.6; max-width: 540px; margin-bottom: 8px;">'
        'Spot suspicious Bitcoin transactions, trace where the money went, and review cases. A graph neural '
        'network scores each transaction by looking at the transactions around it.</p></div>',
        unsafe_allow_html=True,
    )

with col_hero_right:
    if hero_img_path.exists():
        img_b64 = get_base64_img(hero_img_path)
        st.markdown(
            '<div style="position: relative; border-radius: 12px; overflow: hidden; border: 1px solid rgba(255, 255, 255, 0.2); box-shadow: 0 20px 50px rgba(0,0,0,0.8);">'
            f'<img src="data:image/jpeg;base64,{img_b64}" style="width: 100%; display: block; filter: contrast(1.1) brightness(0.95);" />'
            '<div style="position: absolute; inset: 0; background: linear-gradient(180deg, transparent 60%, rgba(10, 11, 14, 0.9) 100%);"></div></div>',
            unsafe_allow_html=True,
        )

# ============================================================
# AT A GLANCE
# ============================================================
theme.section("AT A GLANCE")
theme.kpi_row([
    {"label": "TRANSACTIONS", "value": "203,769", "hint": "Elliptic Bitcoin transaction graph"},
    {"label": "PAYMENT LINKS", "value": "234,355", "hint": "Directed edges between transactions"},
    {"label": "DETECTION MODEL", "value": "ACE-GNN", "hint": "Graph neural network with adaptive context"},
    {"label": "INDIAN BANK BRANCHES", "value": "137K+", "hint": "Geocoded IFSC layer for the map views"},
])


def card_grid(items, per_row):
    """items: (icon, title, text, page file without .py). Cards keep the same height; the link sits inside."""
    for start in range(0, len(items), per_row):
        cols = st.columns(per_row)
        for col, (icon, name, text, page) in zip(cols, items[start:start + per_row]):
            with col, st.container(border=True, height=230):
                st.markdown(
                    f'<span class="agn-card-icon" style="font-size:1.4rem;">{icon}</span>'
                    f'<div class="agn-card-title" style="font-family:\'Oswald\',sans-serif;font-size:1.08rem;'
                    f'text-transform:uppercase;letter-spacing:.04em;">{name}</div>'
                    f'<div class="agn-card-text" style="font-size:.85rem;color:#94a3b8;margin-top:4px;">{text}</div>',
                    unsafe_allow_html=True,
                )
                st.page_link(f"pages/{page}.py", label="Open →")


# ============================================================
# FRAUD OPERATIONS
# ============================================================
theme.section("FRAUD OPERATIONS · FOR INVESTIGATORS")
card_grid([
    ("📡", "Live Monitor", "Score incoming transfers as they arrive", "1_Live_Monitor"),
    ("🔎", "Chain Investigation", "Follow the money from start to end on a map", "2_Chain_Investigation"),
    ("🗂️", "Verification Desk", "Review the evidence and record a decision", "3_Verification"),
    ("🩻", "Transaction X-Ray", "Look inside one transaction and its neighbours", "4_Transaction_Analysis"),
    ("⚔️", "Model Benchmark", "Compare standard models with ACE-GNN", "5_Model_Benchmark"),
], per_row=5)

# ============================================================
# RESEARCH
# ============================================================
theme.section("RESEARCH · FOR REVIEWERS")
st.markdown(
    "<p style='color:#cbd5e1; font-size:1.02rem; max-width: 900px;'>Does choosing how far to look around each "
    "transaction (ACE's routing) actually help? A controlled study with 10 training runs per setup. "
    "<b>Start with “Start here”</b>: it gives the answers in plain words.</p>",
    unsafe_allow_html=True,
)
icons = ["⭐", "🧭", "📊", "📈", "🧱", "⏱️", "📋", "📝"]
card_grid([(i, t, d, f) for i, (f, t, d) in zip(icons, RESEARCH_PAGES)], per_row=4)

st.markdown("<br>", unsafe_allow_html=True)
st.caption(
    "Investigation-support system — automated analysis is advisory, "
    "never an automated accusation. All cases conclude at human officer verification."
)
