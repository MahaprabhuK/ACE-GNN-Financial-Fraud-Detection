from pathlib import Path
import sys
import base64
import streamlit as st

# ============================================================
# PROJECT PATH
# ============================================================
PROJECT_ROOT = Path(__file__).resolve().parents[2]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

# ============================================================
# PAGE CONFIG + DESIGN SYSTEM
# ============================================================
st.set_page_config(
    page_title="ACE-GNN · Financial Detective",
    page_icon="🕵️",
    layout="wide",
)

from src.dashboard import theme
theme.inject()
theme.brand()

# Base64 helper for local image rendering
def get_base64_img(img_path):
    with open(img_path, "rb") as f:
        return base64.b64encode(f.read()).decode()

hero_img_path = Path("C:/Users/Mahaprabhu K/.gemini/antigravity-ide/brain/0bf5f55a-5f1e-4852-84c4-79ee969de724/detective_investigation_banner_1787986775414.jpg")

# ============================================================
# CINEMATIC NOIR HERO SECTION (MATCHES REFERENCE DESIGN)
# ============================================================
col_hero_left, col_hero_right = st.columns([1.3, 1.1])

with col_hero_left:
    st.markdown(
        """
        <div style="padding: 20px 10px 10px 0;">
          <div class="agn-hero-kicker">FINANCIAL FRAUD INTELLIGENCE</div>
          <h1 class="agn-hero-title" style="font-size: clamp(2.8rem, 5vw, 4.2rem); line-height: 0.98; margin-bottom: 18px;">
            FEEL LIKE<br>A REAL<br><span style="color:#ffffff;">FINANCIAL DETECTIVE</span>
          </h1>
          <p style="color: #94a3b8; font-size: 1.05rem; line-height: 1.6; max-width: 540px; margin-bottom: 28px;">
            Expose money-laundering chains, trace root-to-end money legs, and project transactions onto 137,000+ geocoded Indian bank branches using Graph Neural Networks.
          </p>
          <a href="#workspace" class="agn-btn-outline">
            EXPLORE DETECTIVE CONSOLE &nbsp;→
          </a>
        </div>
        """,
        unsafe_allow_html=True
    )

with col_hero_right:
    if hero_img_path.exists():
        img_b64 = get_base64_img(hero_img_path)
        st.markdown(
            f"""
            <div style="position: relative; border-radius: 12px; overflow: hidden; border: 1px solid rgba(255, 255, 255, 0.2); box-shadow: 0 20px 50px rgba(0,0,0,0.8);">
              <img src="data:image/jpeg;base64,{img_b64}" style="width: 100%; display: block; filter: contrast(1.1) brightness(0.95);" />
              <div style="position: absolute; inset: 0; background: linear-gradient(180deg, transparent 60%, rgba(10, 11, 14, 0.9) 100%);"></div>
            </div>
            """,
            unsafe_allow_html=True
        )

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# GET TO KNOW OUR ATMOSPHERE & CAPABILITIES
# ============================================================
theme.section("GET TO KNOW OUR ATMOSPHERE & CAPABILITIES")

theme.kpi_row([
    {
        "label": "TRANSACTIONS MONITORED",
        "value": "203,769",
        "hint": "Elliptic Money-Flow Network",
    },
    {
        "label": "NETWORK EDGES",
        "value": "234,355",
        "hint": "Directed Account Links",
    },
    {
        "label": "GNN ENGINE",
        "value": "ACE-GNN",
        "hint": "Adaptive Context Extraction",
    },
    {
        "label": "INDIAN BANK BRANCHES",
        "value": "137K+",
        "hint": "Geocoded IFSC Layer",
    },
])

st.markdown("<br>", unsafe_allow_html=True)

# ============================================================
# WORKSPACE
# ============================================================
st.markdown("<div id='workspace'></div>", unsafe_allow_html=True)
theme.section("INVESTIGATION MODULES")

cards = [
    (
        "📡",
        "Live Stream Monitor",
        "Score real-time incoming money transfers",
        "1_Live_Monitor",
    ),
    (
        "🔎",
        "Chain Tracing & Map",
        "Reconstruct root-to-end money legs",
        "2_Chain_Investigation",
    ),
    (
        "⚔️",
        "Model Benchmark",
        "Standard ML vs. ACE-GNN proof lab",
        "5_Model_Benchmark",
    ),
    (
        "🗂️",
        "Verification Desk",
        "Officer dossier review & case decisions",
        "3_Verification",
    ),
    (
        "🔍",
        "Transaction X-Ray",
        "In-depth structural node anatomy",
        "4_Transaction_Analysis",
    ),
]

grid = st.columns(5)

for col, (icon, name, text, page) in zip(grid, cards):
    with col:
        st.markdown(
            f"""
            <div class="agn-card" style="min-height: 130px; display: flex; flex-direction: column; justify-content: space-between;">
              <div>
                <span class="agn-card-icon" style="font-size: 1.5rem;">{icon}</span>
                <div class="agn-card-title" style="font-family: 'Oswald', sans-serif; font-size: 1.15rem; text-transform: uppercase; letter-spacing: 0.04em;">{name}</div>
                <div class="agn-card-text" style="font-size: 0.8rem; color: #94a3b8; margin-top: 4px;">{text}</div>
              </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.page_link(
            f"pages/{page}.py",
            label="LAUNCH MODULE →",
        )

st.markdown("<br>", unsafe_allow_html=True)
st.caption(
    "Investigation-support system — automated analysis is advisory, "
    "never an automated accusation. All cases conclude at human officer verification."
)
