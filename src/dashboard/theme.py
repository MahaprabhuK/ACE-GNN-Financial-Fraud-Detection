import streamlit as st


# ============================================================
# ACE-GNN DESIGN SYSTEM  ·  v3 "opencode"
#
# Flat, light, border-driven aesthetic modelled on
# opencode.ai: white surfaces, near-black text, Apple-blue
# accent, IBM Plex typography, crisp hairlines, no glow.
# ============================================================

ACCENT = "#007aff"

ACCENT_HOVER = "#0056b3"

RED = "#ff3b30"

AMBER = "#ff9f0a"

GREEN = "#30d158"


# ============================================================
# GLOBAL STYLESHEET
# ============================================================

_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Oswald:wght@400;500;600;700&family=Plus+Jakarta+Sans:wght@300;400;500;600;700&family=Fira+Code:wght@400;500;600&display=swap');

:root {
  --bg: #0a0b0e;
  --surface: rgba(18, 20, 26, 0.85);
  --elevated: rgba(28, 32, 42, 0.9);
  --text: #f8fafc;
  --text-2: #cbd5e1;
  --muted: #64748b;
  --accent: #38bdf8;
  --accent-hover: #0284c7;
  --green: #34d399;
  --amber: #fbbf24;
  --red: #f87171;
  --border: rgba(255, 255, 255, 0.16);
  --border-muted: rgba(255, 255, 255, 0.08);
}

/* ---------- App shell ---------- */

.stApp {
  background-color: #0a0b0e;
  background-image: radial-gradient(ellipse at 50% 0%, rgba(30, 41, 59, 0.3) 0%, transparent 70%);
}

.stApp header[data-testid="stHeader"] {
  background: transparent;
}

#MainMenu, footer { visibility: hidden; }

.block-container { padding-top: 1rem; max-width: 1400px; }

h1, h2, h3, h4 {
  font-family: 'Oswald', sans-serif !important;
  color: var(--text);
  text-transform: uppercase;
  letter-spacing: 0.04em;
}

.stApp, .stApp p, .stApp span, .stApp label {
  font-family: 'Plus Jakarta Sans', sans-serif;
  color: var(--text);
}

code, pre {
  font-family: 'Fira Code', monospace !important;
}

/* keep Streamlit's icon font: the span rules above would otherwise print icon names
   such as "_arrow_right" / "keyboard_arrow_down" as text on expanders and menus */
[data-testid="stIconMaterial"], .material-symbols-rounded, [class*="material-symbols"] {
  font-family: 'Material Symbols Rounded' !important;
}

hr { border-color: var(--border-muted); }

::-webkit-scrollbar { width: 8px; height: 8px; }
::-webkit-scrollbar-thumb { background: rgba(255, 255, 255, 0.2); border-radius: 4px; }
::-webkit-scrollbar-track { background: transparent; }

::selection { background: rgba(255, 255, 255, 0.25); }

/* ---------- Sidebar ---------- */

section[data-testid="stSidebar"] {
  background: #0d0e12 !important;
  border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
}

section[data-testid="stSidebar"] * {
  font-family: 'Plus Jakarta Sans', sans-serif;
}

nav[data-testid="stSidebarNav"] { padding: .5rem .5rem 0 !important; }

nav[data-testid="stSidebarNav"] a {
  margin: 3px 4px !important;
  padding: 10px 14px !important;
  border-radius: 6px !important;
  transition: all .2s ease !important;
  font-family: 'Oswald', sans-serif !important;
  text-transform: uppercase;
  letter-spacing: 0.06em;
  font-size: 0.95rem !important;
}

nav[data-testid="stSidebarNav"] a:hover {
  background: rgba(255, 255, 255, 0.08) !important;
  color: #ffffff !important;
}

nav[data-testid="stSidebarNav"] a[aria-current="page"] {
  background: rgba(255, 255, 255, 0.14) !important;
  border-left: 3px solid #ffffff !important;
}

nav[data-testid="stSidebarNav"] a[aria-current="page"] span {
  color: #ffffff !important;
  font-weight: 700;
}

/* Kill sidebar collapse chevron + its tooltip */

[data-testid="stSidebarCollapsedControl"],
[data-testid="stBaseButton-headerNoPadding"] {
  display: none !important;
}

/* ---------- Widgets & Buttons ---------- */

.stButton > button {
  width: 100%;
  border-radius: 4px;
  border: 1px solid rgba(255, 255, 255, 0.35);
  background: transparent;
  color: var(--text);
  font-family: 'Oswald', sans-serif;
  text-transform: uppercase;
  letter-spacing: 0.1em;
  font-size: 0.92rem;
  padding: 10px 20px;
  transition: all .25s ease;
}

.stButton > button:hover {
  background: #ffffff;
  border-color: #ffffff;
  color: #0a0b0e;
  box-shadow: 0 0 20px rgba(255, 255, 255, 0.25);
}

.stButton > button[kind="primary"] {
  background: #ffffff;
  border: 1px solid #ffffff;
  color: #0a0b0e;
}

.stButton > button[kind="primary"]:hover {
  background: #e2e8f0;
  border-color: #e2e8f0;
}

/* the global ".stApp p, span" text colour would make text on white buttons invisible */
.stButton > button[kind="primary"] p, .stButton > button[kind="primary"] span,
.stButton > button:hover p, .stButton > button:hover span {
  color: #0a0b0e !important;
}

/* ---------- Noir Hero Banner ---------- */

.agn-hero {
  background: #111319;
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 12px;
  padding: 36px 40px;
  box-shadow: 0 16px 48px rgba(0, 0, 0, 0.6);
  position: relative;
  overflow: hidden;
}

.agn-hero-kicker {
  font-family: 'Oswald', sans-serif;
  font-size: .85rem;
  font-weight: 600;
  letter-spacing: .25em;
  text-transform: uppercase;
  color: #94a3b8;
  margin-bottom: 12px;
}

.agn-hero-title {
  font-family: 'Oswald', sans-serif !important;
  font-size: clamp(2.2rem, 4vw, 3.6rem);
  line-height: 1.05;
  font-weight: 700;
  text-transform: uppercase;
  letter-spacing: 0.03em;
  margin: 0;
  color: #ffffff;
}

.agn-gradient-text {
  color: #ffffff;
  -webkit-text-fill-color: #ffffff;
}

.agn-hero-sub {
  color: #94a3b8;
  font-size: 1.02rem;
  max-width: 620px;
  margin: 16px 0 24px;
  line-height: 1.6;
}

.agn-btn-outline {
  display: inline-flex;
  align-items: center;
  gap: 10px;
  padding: 12px 28px;
  border: 1px solid rgba(255, 255, 255, 0.6);
  border-radius: 4px;
  background: transparent;
  color: #ffffff;
  font-family: 'Oswald', sans-serif;
  font-size: 0.95rem;
  font-weight: 600;
  letter-spacing: 0.12em;
  text-transform: uppercase;
  text-decoration: none !important;
  transition: all 0.25s ease;
}

.agn-btn-outline:hover {
  background: #ffffff;
  color: #0a0b0e !important;
  box-shadow: 0 0 24px rgba(255, 255, 255, 0.3);
}

.agn-kpi {
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 8px;
  background: #12141c;
  padding: 18px 20px;
  transition: all .25s ease;
}

.agn-kpi:hover {
  border-color: rgba(255, 255, 255, 0.35);
  background: #181b26;
  transform: translateY(-2px);
}

.agn-card {
  border: 1px solid rgba(255, 255, 255, 0.12);
  border-radius: 8px;
  background: #12141c;
  padding: 22px 24px;
  transition: all .25s ease;
}

.agn-card:hover {
  border-color: rgba(255, 255, 255, 0.4);
  background: #181b26;
  transform: translateY(-3px);
}



/* ---------- Chips & pills ---------- */

.agn-chip {
  display: inline-flex;
  align-items: center;
  gap: 6px;
  padding: 4px 11px;
  border-radius: 999px;
  border: 1px solid var(--border);
  background: var(--bg);
  font-size: .74rem;
  font-weight: 500;
  color: var(--text-2);
}

.agn-pill {
  display: inline-flex;
  align-items: center;
  gap: 7px;
  padding: 5px 13px;
  border-radius: 999px;
  font-size: .74rem;
  font-weight: 600;
  letter-spacing: .05em;
}

.agn-pill-high   { color:#c62b23; background:#ffebe9; border:1px solid #ffc7c2; }
.agn-pill-medium { color:#a36a00; background:#fff3e0; border:1px solid #ffe0b0; }
.agn-pill-low    { color:#1e7c34; background:#e8f9ec; border:1px solid #bfeccb; }
/* pill text is a <span>; keep its own colour instead of the global span colour */
.stApp .agn-pill-high   { color:#c62b23 !important; }
.stApp .agn-pill-medium { color:#a36a00 !important; }
.stApp .agn-pill-low    { color:#1e7c34 !important; }

.agn-dot {
  width: 7px; height: 7px; border-radius: 50%;
  background: currentColor;
}

.agn-dot-live { opacity: 1; }

/* ---------- Head-to-Head Comparison Cards ---------- */

.agn-vs-container {
  display: grid;
  grid-template-columns: 1fr 1fr;
  gap: 20px;
  margin: 16px 0;
}

.agn-vs-card {
  border: 1px solid rgba(255, 255, 255, 0.14);
  border-radius: 8px;
  background: #141620;
  padding: 22px;
  position: relative;
  color: #ffffff;
}

.agn-vs-card-fail {
  border-color: rgba(248, 113, 113, 0.4);
  background: #171822;
}

.agn-vs-card-success {
  border: 1px solid rgba(255, 255, 255, 0.3) !important;
  background: #171a26 !important;
}

.agn-vs-title {
  font-size: 1.05rem;
  font-weight: 700;
  display: flex;
  align-items: center;
  justify-content: space-between;
  color: #ffffff;
}

.agn-vs-badge-fail {
  background: rgba(248, 113, 113, 0.18);
  color: #f87171;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 4px;
  border: 1px solid rgba(248, 113, 113, 0.35);
  font-family: 'Oswald', sans-serif;
  letter-spacing: 0.05em;
}

.agn-vs-badge-success {
  background: rgba(52, 211, 153, 0.18);
  color: #34d399;
  font-size: 0.72rem;
  font-weight: 700;
  padding: 4px 10px;
  border-radius: 4px;
  border: 1px solid rgba(52, 211, 153, 0.35);
  font-family: 'Oswald', sans-serif;
  letter-spacing: 0.05em;
}



.agn-vs-metric {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 2rem;
  font-weight: 700;
  margin: 12px 0 6px;
}


/* ---------- Section labels ---------- */

.agn-section {
  display: flex;
  align-items: center;
  gap: 12px;
  margin: 28px 0 12px;
}

.agn-section-label {
  font-size: .72rem;
  font-weight: 700;
  letter-spacing: .2em;
  text-transform: uppercase;
  color: var(--muted);
  white-space: nowrap;
}

.agn-section-rule {
  height: 1px;
  flex: 1;
  background: var(--border-muted);
}

/* ---------- Cards ---------- */

.agn-card {
  border: 1px solid var(--border-muted);
  border-radius: 10px;
  background: var(--bg);
  padding: 16px 18px;
  transition: all .15s ease;
  display: block;
}

.agn-card:hover {
  border-color: var(--border);
  background: var(--surface);
}

.agn-card-icon { font-size: 1.3rem; display: block; margin-bottom: 8px; }
.agn-card-title { font-weight: 600; font-size: .95rem; }
.agn-card-text { color: var(--muted); font-size: .82rem; margin-top: 3px; }

/* ---------- KPI tiles ---------- */

.agn-kpi {
  position: relative;
  border: 1px solid var(--border-muted);
  border-radius: 10px;
  background: var(--bg);
  padding: 14px 16px;
  transition: all .15s ease;
}

.agn-kpi:hover { border-color: var(--border); background: var(--surface); }

.agn-kpi-glow { display: none; }

.agn-kpi-label {
  font-size: .66rem;
  font-weight: 600;
  letter-spacing: .14em;
  text-transform: uppercase;
  color: var(--muted);
}

.agn-kpi-value {
  font-family: 'IBM Plex Mono', monospace;
  font-size: 1.35rem;
  font-weight: 600;
  margin-top: 5px;
  color: var(--text);
}

.agn-kpi-hint { color: var(--muted); font-size: .74rem; margin-top: 3px; }

/* ---------- Probability meter ---------- */

.agn-meter {
  height: 5px;
  border-radius: 3px;
  background: var(--border-muted);
  overflow: hidden;
}

.agn-meter-fill {
  height: 100%;
  border-radius: 3px;
  background: linear-gradient(90deg, var(--green), var(--amber), var(--red));
}

/* ---------- Account card ---------- */

.agn-acct {
  display: grid;
  grid-template-columns: 46px 1fr auto;
  gap: 14px;
  align-items: center;
  border: 1px solid var(--border-muted);
  border-radius: 10px;
  background: var(--bg);
  padding: 11px 15px;
  transition: all .15s ease;
}

.agn-acct:hover {
  border-color: var(--border);
  background: var(--surface);
}

.agn-acct-flagged {
  border-color: #ffc7c2;
  background: #fffafa;
}

.agn-acct-flagged:hover {
  border-color: var(--red);
}

.agn-avatar {
  width: 46px; height: 46px;
  border-radius: 8px;
  display: flex; align-items: center; justify-content: center;
  font-size: 1.1rem;
  background: rgba(0,122,255,0.08);
  border: 1px solid rgba(0,122,255,0.22);
}

.agn-avatar-red { background: rgba(255,59,48,0.08); border-color: rgba(255,59,48,0.25); }

.agn-acct-name { font-weight: 600; font-size: .88rem; }

.agn-acct-meta { color: var(--muted); font-size: .76rem; margin-top: 2px; }

.agn-mono {
  font-family: 'IBM Plex Mono', monospace;
  font-size: .72rem;
  color: var(--muted);
}

.agn-acct-right { text-align: right; min-width: 150px; }

.agn-amt {
  font-family: 'IBM Plex Mono', monospace;
  font-weight: 600;
  font-size: .9rem;
  color: var(--text);
}

/* ---------- Pipeline strip ---------- */

.agn-flow {
  display: flex;
  align-items: stretch;
  gap: 0;
  flex-wrap: wrap;
  row-gap: 14px;
}

.agn-flow-node {
  flex: 1 1 150px;
  min-width: 150px;
  position: relative;
  border: 1px solid var(--border-muted);
  border-radius: 10px;
  background: var(--bg);
  padding: 12px 14px;
  margin-right: 26px;
  transition: all .15s ease;
}

.agn-flow-node:last-child { margin-right: 0; }

.agn-flow-node:hover {
  border-color: var(--accent);
  background: var(--surface);
}

.agn-flow-node::after {
  content: "→";
  position: absolute;
  right: -20px;
  top: 50%;
  transform: translateY(-50%);
  color: var(--border);
  font-weight: 600;
}

.agn-flow-node:last-child::after { content: none; }

.agn-flow-step {
  font-family: 'IBM Plex Mono', monospace;
  font-size: .64rem;
  font-weight: 600;
  letter-spacing: .14em;
  color: var(--accent);
}

.agn-flow-name { font-weight: 600; font-size: .88rem; margin-top: 3px; }

.agn-flow-text { color: var(--muted); font-size: .73rem; margin-top: 2px; line-height: 1.45; }

/* ---------- Page links (native, styled) ---------- */

[data-testid="stPageLink"] a {
  color: var(--accent) !important;
  font-weight: 600;
  font-size: .85rem;
  text-decoration: none !important;
}

[data-testid="stPageLink"] a:hover {
  text-decoration: underline !important;
}
"""


def inject():

    st.markdown(
        _CSS,
        unsafe_allow_html=True,
    )

    from src.dashboard.investigation_desk import mount as desk_mount

    desk_mount()


def brand():

    st.sidebar.markdown(
        """
<div style="display:flex;align-items:center;gap:10px;padding:4px 4px 2px;">
  <div style="width:34px;height:34px;border-radius:8px;display:flex;align-items:center;justify-content:center;font-size:.95rem;background:#007aff;color:#ffffff;font-weight:700;">A</div>
  <div>
    <div style="font-family:'Oswald',sans-serif;font-weight:700;font-size:.95rem;line-height:1.1;color:#f8fafc;">ACE·GNN</div>
    <div style="font-size:.62rem;color:#94a3b8;letter-spacing:.16em;">FRAUD DETECTION</div>
  </div>
</div>
""",
        unsafe_allow_html=True,
    )


# ============================================================
# COMPONENTS
# ============================================================

def header(
    kicker,
    title_html,
    subtitle=None,
    badge_html=None,
):

    sub = (
        f"<p class='agn-hero-sub'>{subtitle}</p>"
        if subtitle
        else ""
    )

    badge = (
        f"<div>{badge_html}</div>"
        if badge_html
        else ""
    )

    # one line, no blank lines: Markdown ends an HTML block at a blank line and would print
    # the remaining closing tags as text when subtitle/badge are empty
    st.markdown(
        f'<div class="agn-hero"><div class="agn-hero-row"><div>'
        f'<div class="agn-hero-kicker">{kicker}</div>'
        f'<h1 class="agn-hero-title">{title_html}</h1>{sub}</div>{badge}</div></div>',
        unsafe_allow_html=True,
    )


def section(label):

    st.markdown(
        f"""
<div class="agn-section">
  <span class="agn-section-label">{label}</span>
  <span class="agn-section-rule"></span>
</div>
""",
        unsafe_allow_html=True,
    )


def kpi_row(items):

    cols = st.columns(len(items))

    for col, item in zip(cols, items):

        with col:

            st.markdown(
                f"""
<div class="agn-kpi">
  <div class="agn-kpi-glow" style="background:{item.get('glow', '#007aff')};"></div>
  <div class="agn-kpi-label">{item['label']}</div>
  <div class="agn-kpi-value" style="color:{item.get('color', 'var(--text)')};">{item['value']}</div>
  <div class="agn-kpi-hint">{item.get('hint', '')}</div>
</div>
""",
                unsafe_allow_html=True,
            )


def risk_pill(level):

    mapping = {
        "HIGH": ("agn-pill-high", "HIGH RISK"),
        "MEDIUM": ("agn-pill-medium", "MEDIUM RISK"),
        "LOW": ("agn-pill-low", "LOW RISK"),
    }

    css_class, label = mapping[level]

    return f"""
<span class="agn-pill {css_class}"><span class="agn-dot"></span>{label}</span>
"""


def probability_meter(fraction):

    percent = int(round(min(max(fraction, 0), 1) * 100))

    return f'<div style="margin-top:7px;"><div class="agn-meter"><div class="agn-meter-fill" style="width:{percent}%;"></div></div></div>'



def account_card(record, role="HOP"):

    icons = {"ROOT": "🏦", "FLAGGED": "🚩", "HOP": "👤", "END": "🏁"}

    icon = icons.get(role, "👤")

    flagged_class = " agn-acct-flagged" if record["is_flagged"] else ""

    avatar_class = " agn-avatar-red" if record["is_flagged"] else ""

    role_color = (
        "var(--red)"
        if record["is_flagged"]
        else "var(--muted)"
    )

    return f"""
<div class="agn-acct{flagged_class}">
  <div class="agn-avatar{avatar_class}">{icon}</div>
  <div>
    <div class="agn-acct-name">{record['holder'].title()}
      <span style="font-size:.62rem;font-weight:600;letter-spacing:.12em;color:{role_color};margin-left:8px;">{role}</span>
    </div>
    <div class="agn-acct-meta">
      {record['bank'].title()} · {record['branch'].title()} · IFSC <b>{record['ifsc']}</b> · {record['city'].title()}
    </div>
    <div class="agn-mono">A/C {record['account_id']} · tx {record['tx_id']}</div>
  </div>
  <div class="agn-acct-right">
    <div class="agn-amt">₹{record['amount_inr']:,.0f}</div>
    <div class="agn-mono" style="margin:3px 0;">p&nbsp;&nbsp;{record['fraud_probability']:.3f}</div>
    {probability_meter(record['fraud_probability'])}
  </div>
</div>
"""


def pipeline_strip(steps):

    nodes = []

    for index, (name, text) in enumerate(steps, start=1):

        nodes.append(f"""
<div class="agn-flow-node">
  <div class="agn-flow-step">{index:02d}</div>
  <div class="agn-flow-name">{name}</div>
  <div class="agn-flow-text">{text}</div>
</div>
""")

    st.markdown(
        f"<div class='agn-flow'>{''.join(nodes)}</div>",
        unsafe_allow_html=True,
    )


def live_badge(text="LIVE"):

    return f"""
<span class="agn-pill agn-pill-high"><span class="agn-dot agn-dot-live"></span>{text}</span>
"""


def empty_state(icon, title, text):

    return f"""
<div class="agn-card" style="text-align:center;padding:44px;">
  <span class="agn-card-icon" style="font-size:2rem;">{icon}</span>
  <div class="agn-card-title">{title}</div>
  <div class="agn-card-text">{text}</div>
</div>
"""


# ============================================================
# PLOTLY HELPERS
# ============================================================

def style_figure(figure, height=520):

    figure.update_layout(
        height=height,
        margin=dict(l=10, r=10, t=24, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        font=dict(family="'IBM Plex Sans', sans-serif", color="#1d1d1f"),
    )

    return figure
