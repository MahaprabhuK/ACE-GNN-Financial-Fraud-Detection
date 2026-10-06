import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# Ensure output directory exists
os.makedirs('figures', exist_ok=True)

# Set global styles for publication-quality IEEE figures
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# Custom IEEE Academic Palette
BG_COLOR = '#FFFFFF'
PANEL_BG = '#F8FAFC'
PRIMARY_DARK = '#0F172A'    # Charcoal / Deep slate
BORDER_COLOR = '#94A3B8'    # Slate border
TEXT_COLOR = '#1E293B'      # Dark slate text
TEXT_MUTED = '#475569'      # Muted slate text

# Accent colors
BLUE_MAIN = '#1D4ED8'      # IEEE Primary Blue
BLUE_LIGHT = '#EFF6FF'     # Light blue box
BLUE_BORDER = '#3B82F6'

TEAL_MAIN = '#0D9488'      # ACE Module Teal
TEAL_LIGHT = '#F0FDFA'     # Light teal box
TEAL_BORDER = '#14B8A6'

AMBER_MAIN = '#D97706'     # Caution / Split / Threshold
AMBER_LIGHT = '#FFFBEB'
AMBER_BORDER = '#F59E0B'

GREEN_MAIN = '#15803D'     # Success / Causal / Low Hop
GREEN_LIGHT = '#F0FDF4'
GREEN_BORDER = '#22C55E'

PURPLE_MAIN = '#6D28D9'    # High Hop / Complex
PURPLE_LIGHT = '#F5F3FF'
PURPLE_BORDER = '#8B5CF6'

RED_MAIN = '#B91C1C'       # Future / Excluded
RED_LIGHT = '#FEF2F2'
RED_BORDER = '#EF4444'

GRAY_BORDER = '#CBD5E1'

def add_header(ax, title, subtitle):
    ax.text(0.5, 0.97, title, fontsize=16, fontweight='bold', ha='center', va='center', color=PRIMARY_DARK)
    ax.text(0.5, 0.938, subtitle, fontsize=11, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, style='italic')

def draw_container(ax, x, y, width, height, title="", subtitle="", bg_color=PANEL_BG, border_color=BORDER_COLOR, 
                   title_color=PRIMARY_DARK, title_size=11.5, subtitle_size=9.5, corner_radius=0.015, linewidth=1.2):
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={corner_radius}",
                         facecolor=bg_color, edgecolor=border_color,
                         linewidth=linewidth, linestyle='-', zorder=2)
    ax.add_patch(box)
    
    cx = x + width / 2.0
    if title:
        ax.text(cx, y + height - 0.025, title, fontsize=title_size, fontweight='bold', ha='center', va='top', color=title_color, zorder=3)
    if subtitle:
        ax.text(cx, y + height - 0.055, subtitle, fontsize=subtitle_size, fontweight='normal', ha='center', va='top', color=TEXT_MUTED, zorder=3)
    return box

def draw_card(ax, x, y, width, height, title="", text_lines=None, bg_color='white', border_color=BORDER_COLOR,
              title_color=PRIMARY_DARK, title_size=10, body_size=8.5, corner_radius=0.012, linewidth=1.0):
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={corner_radius}",
                         facecolor=bg_color, edgecolor=border_color,
                         linewidth=linewidth, linestyle='-', zorder=3)
    ax.add_patch(box)
    
    cx = x + width / 2.0
    cy = y + height / 2.0
    
    if title and text_lines:
        ax.text(cx, y + height - 0.02, title, fontsize=title_size, fontweight='bold', ha='center', va='top', color=title_color, zorder=4)
        total_lines = len(text_lines)
        start_y = y + height - 0.048
        for i, line in enumerate(text_lines):
            ax.text(cx, start_y - i * 0.026, line, fontsize=body_size, ha='center', va='top', color=TEXT_COLOR, zorder=4)
    elif title:
        ax.text(cx, cy, title, fontsize=title_size, fontweight='bold', ha='center', va='center', color=title_color, zorder=4)
    elif text_lines:
        start_y = cy + (len(text_lines) - 1) * 0.013
        for i, line in enumerate(text_lines):
            ax.text(cx, start_y - i * 0.026, line, fontsize=body_size, ha='center', va='center', color=TEXT_COLOR, zorder=4)

def draw_arrow(ax, start, end, label="", color=PRIMARY_DARK, style='-|>', lw=1.5, ls='-', connectionstyle="arc3,rad=0", text_offset=(0, 0)):
    arrow = FancyArrowPatch(start, end,
                            arrowstyle=style, mutation_scale=14,
                            color=color, linewidth=lw, linestyle=ls,
                            connectionstyle=connectionstyle, zorder=5)
    ax.add_patch(arrow)
    
    if label:
        mx = (start[0] + end[0]) / 2.0 + text_offset[0]
        my = (start[1] + end[1]) / 2.0 + text_offset[1]
        ax.text(mx, my, label, fontsize=8.5, fontweight='bold', color=color,
                ha='center', va='center', bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.95), zorder=6)

# ==============================================================================
# FIGURE 1 — OVERALL ARCHITECTURE
# ==============================================================================
def create_figure_1():
    fig, ax = plt.subplots(figsize=(16, 9), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 1: Overall ACE-GNN System Architecture",
               "Adaptive Context Routing Pipeline for Temporal Financial Fraud Detection")

    # Stage 1: Input Data (x: 0.02 -> 0.18)
    draw_container(ax, 0.02, 0.11, 0.16, 0.78, title="Stage 1: Input Data", subtitle="Temporal Graph",
                   bg_color='#FAFAFA', border_color=GRAY_BORDER, title_size=11, subtitle_size=9)

    draw_card(ax, 0.035, 0.62, 0.13, 0.16, title="Transaction Graph",
              text_lines=[r"Dynamic Graph $G_t=(V, E_t)$", "Elliptic Bitcoin Dataset"],
              bg_color='white', border_color=BORDER_COLOR)

    draw_card(ax, 0.035, 0.32, 0.13, 0.16, title="Target Transaction",
              text_lines=[r"Target Node $v$ at time $t$", r"Causal Horizon $\leq t$"],
              bg_color='white', border_color=BORDER_COLOR)

    draw_arrow(ax, (0.10, 0.62), (0.10, 0.48), color=PRIMARY_DARK)
    draw_arrow(ax, (0.165, 0.40), (0.20, 0.40), label=r"Extract $N_1(v)$", color=PRIMARY_DARK, text_offset=(0, 0.035))

    # Stage 2: ACE Routing Module (x: 0.20 -> 0.65) -- HIGHLIGHTED
    draw_container(ax, 0.20, 0.11, 0.45, 0.78, title="Stage 2: ACE Context-Routing Front-End", 
                   subtitle="External, Rule-Based Pre-Extraction Module (Zero Trainable Routing Parameters)",
                   bg_color=TEAL_LIGHT, border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=11.5, subtitle_size=9.5, linewidth=1.6)

    # Box A: Structural Score Calculation (x: 0.22 -> 0.41)
    draw_card(ax, 0.215, 0.16, 0.19, 0.60, title="Topology Structural Score",
              text_lines=[
                  "Calculates Local Deficit:",
                  "",
                  r"$C(v) = 0.70(1 - x_{\mathrm{deg}})",
                  r"+ 0.30(1 - x_{\mathrm{dens}})$",
                  "",
                  "Fixed Design Weights:",
                  r"$w_{\mathrm{deg}}=0.70, w_{\mathrm{dens}}=0.30$"
              ],
              bg_color='white', border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=10.5, body_size=8.5)

    draw_arrow(ax, (0.405, 0.46), (0.435, 0.46), color=TEAL_MAIN)

    # Box B: Dynamic Hop Selection (x: 0.435 -> 0.635)
    draw_container(ax, 0.435, 0.16, 0.20, 0.60, title="Adaptive Context Depth", subtitle="Key Research Variable",
                   bg_color='white', border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=10.5, subtitle_size=8.5)

    draw_card(ax, 0.45, 0.56, 0.17, 0.13, title="1-Hop Context",
              text_lines=[r"$C(v) < 0.86$ (P40)", "Low Complexity / Fast"],
              bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=9.5, body_size=8)

    draw_card(ax, 0.45, 0.39, 0.17, 0.13, title="2-Hop Context",
              text_lines=[r"$0.86 \leq C(v) < 0.93$ (P70)", "Moderate Context Depth"],
              bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=9.5, body_size=8)

    draw_card(ax, 0.45, 0.22, 0.17, 0.13, title="3-Hop Context",
              text_lines=[r"$C(v) \geq 0.93$", "High Complexity Context"],
              bg_color=PURPLE_LIGHT, border_color=PURPLE_BORDER, title_color=PURPLE_MAIN, title_size=9.5, body_size=8)

    # Hop Outflow Arrows
    draw_arrow(ax, (0.62, 0.625), (0.67, 0.625), color=GREEN_MAIN)
    draw_arrow(ax, (0.62, 0.455), (0.67, 0.455), color=AMBER_MAIN)
    draw_arrow(ax, (0.62, 0.285), (0.67, 0.285), color=PURPLE_MAIN)

    # Stage 3: GNN Backbone (x: 0.67 -> 0.84)
    draw_container(ax, 0.67, 0.11, 0.17, 0.78, title="Stage 3: GNN Backbone", subtitle="Unmodified Message Passing",
                   bg_color=BLUE_LIGHT, border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=11, subtitle_size=9, linewidth=1.5)

    draw_card(ax, 0.685, 0.52, 0.14, 0.24, title="Local Subgraph Extraction",
              text_lines=[
                  r"Extract $N_k(v)$ at time $t$",
                  "+",
                  "Top-10 Degree Truncation",
                  "(Limits hub expansion)"
              ],
              bg_color='white', border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=9.5, body_size=8)

    draw_arrow(ax, (0.755, 0.52), (0.755, 0.42), color=BLUE_MAIN)

    draw_card(ax, 0.685, 0.18, 0.14, 0.24, title="GNN Backbone",
              text_lines=[
                  "Evaluated Backbones:",
                  "• GCN",
                  "• GraphSAGE",
                  "• GAT",
                  "Forward Message Passing"
              ],
              bg_color='white', border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=10, body_size=8)

    draw_arrow(ax, (0.825, 0.30), (0.86, 0.30), color=PRIMARY_DARK)

    # Stage 4: Output (x: 0.86 -> 0.98)
    draw_container(ax, 0.86, 0.11, 0.12, 0.78, title="Stage 4: Output", subtitle="Fraud Classifier",
                   bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=11, subtitle_size=9)

    draw_card(ax, 0.875, 0.36, 0.09, 0.24, title="Fraud Prediction",
              text_lines=[
                  "Probability Score",
                  r"$\hat{y}_v \in [0, 1]$",
                  "",
                  "(Licit vs. Illicit)"
              ],
              bg_color='white', border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=9.5, body_size=8)

    # Bottom Architectural Callout Notes
    callout_box = FancyBboxPatch((0.02, 0.015), 0.96, 0.075, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor='#F1F5F9', edgecolor=BORDER_COLOR, linewidth=1.0, zorder=2)
    ax.add_patch(callout_box)
    
    note_text = (
        "Key Architectural Distinctions:  1. ACE acts strictly as an external context-routing module; downstream GNN backbones (GCN, GraphSAGE, GAT) remain fully unmodified.\n"
        "2. Zero Trainable Routing Parameters: Structural scoring weights (0.70 degree / 0.30 density) are fixed theoretical design parameters.\n"
        "3. Key Research Variable: Adaptive hop-depth selection dynamically balances inference latency and neighborhood context per transaction."
    )
    ax.text(0.5, 0.052, note_text, fontsize=8.5, fontweight='bold', color=TEXT_COLOR, ha='center', va='center', linespacing=1.35, zorder=3)

    filepath = os.path.join('figures', 'architecture.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 1 to {filepath}")

# ==============================================================================
# FIGURE 2 — TEMPORAL / CAUSAL PROTOCOL
# ==============================================================================
def create_figure_2():
    fig, ax = plt.subplots(figsize=(16, 9.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 2: Causal Temporal Protocol and Zero-Lookahead Context Boundary",
               "Chronological Dataset Partitioning and Causal Information Isolation across All Evaluated Pipelines")

    # Section 1: Chronological Dataset Split Timeline (Top Container)
    draw_container(ax, 0.02, 0.69, 0.96, 0.21, title="1. Chronological Elliptic Dataset Partitioning (Timestamps 1–49)", subtitle="",
                   bg_color=PANEL_BG, border_color=BORDER_COLOR, title_size=11, corner_radius=0.015)

    # Timeline Base Line
    ax.plot([0.05, 0.95], [0.74, 0.74], color=PRIMARY_DARK, lw=2.5, zorder=3)

    # Split Banners
    train_box = FancyBboxPatch((0.05, 0.76), 0.58, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                               facecolor=BLUE_LIGHT, edgecolor=BLUE_BORDER, lw=1.2, zorder=3)
    ax.add_patch(train_box)
    ax.text(0.34, 0.80, "Training Split: Timestamps 1–34 (29,894 Transactions)", fontsize=10, fontweight='bold', color=BLUE_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.34, 0.775, r"Threshold Calibration ($T_1=0.86, T_2=0.93$) & Model Weights Training", fontsize=8.5, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    val_box = FancyBboxPatch((0.64, 0.76), 0.13, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                             facecolor=AMBER_LIGHT, edgecolor=AMBER_BORDER, lw=1.2, zorder=3)
    ax.add_patch(val_box)
    ax.text(0.705, 0.80, "Validation: 35–40", fontsize=9.5, fontweight='bold', color=AMBER_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.705, 0.775, "Checkpoint Selection", fontsize=8, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    test_box = FancyBboxPatch((0.78, 0.76), 0.17, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                              facecolor=GREEN_LIGHT, edgecolor=GREEN_BORDER, lw=1.2, zorder=3)
    ax.add_patch(test_box)
    ax.text(0.865, 0.80, "Test: 41–49 (9,973 Labeled)", fontsize=9.5, fontweight='bold', color=GREEN_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.865, 0.775, "Zero-Lookahead Evaluation", fontsize=8, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    # Tick marks on timeline
    ticks = [(0.05, "t=1"), (0.63, "t=34"), (0.77, "t=40"), (0.95, "t=49")]
    for tx, tlabel in ticks:
        ax.plot([tx, tx], [0.72, 0.76], color=PRIMARY_DARK, lw=2, zorder=4)
        ax.text(tx, 0.705, tlabel, fontsize=9, fontweight='bold', color=PRIMARY_DARK, ha='center', va='top', zorder=4)


    # Section 2: Zero-Lookahead Causal Horizon Diagram (Middle Container)
    draw_container(ax, 0.02, 0.21, 0.96, 0.45, title="2. Zero-Lookahead Causal Boundary for Target Transaction at Timestamp t", subtitle="",
                   bg_color='white', border_color=BORDER_COLOR, title_size=11, corner_radius=0.015)

    # Left Side: Available Causal History
    causal_box = FancyBboxPatch((0.04, 0.24), 0.43, 0.36, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor=GREEN_LIGHT, edgecolor=GREEN_BORDER, lw=1.5, zorder=3)
    ax.add_patch(causal_box)
    ax.text(0.255, 0.555, r"Available Causal Information ($\leq t$)", fontsize=11, fontweight='bold', color=GREEN_MAIN, ha='center', zorder=4)
    ax.text(0.255, 0.515, "Graph Context Construction Restricted to Past & Present Transactions", fontsize=8.5, color=TEXT_MUTED, ha='center', zorder=4)

    # Sub-bullets inside Causal Box
    causal_items = [
        r"• Neighborhood Expansion: Only edges with timestamp $\leq t$ are traversed.",
        r"• Degree & Density Calculation: Computed strictly on snapshot $G_{\leq t}$.",
        r"• Prevents Data Leakage: Realistic real-time transaction surveillance.",
        r"• Reference Graph: Uses sequential causal snapshots, not full future graph."
    ]
    for i, item in enumerate(causal_items):
        ax.text(0.06, 0.44 - i*0.05, item, fontsize=8.5, color=TEXT_COLOR, va='center', zorder=4)

    # Vertical Causal Wall (Barrier)
    ax.axvline(x=0.50, ymin=0.24, ymax=0.64, color=RED_MAIN, lw=3, ls='--', zorder=5)
    ax.text(0.50, 0.61, "STRICT CAUSAL BOUNDARY", fontsize=9, fontweight='bold', color=RED_MAIN, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=RED_MAIN, lw=1.5), zorder=6)
    ax.text(0.50, 0.22, "No Future Edge Lookahead", fontsize=8.5, fontweight='bold', color=RED_MAIN, ha='center', va='top', zorder=6)

    # Right Side: Excluded Future Information
    future_box = FancyBboxPatch((0.53, 0.24), 0.43, 0.36, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor=RED_LIGHT, edgecolor=RED_BORDER, lw=1.5, zorder=3)
    ax.add_patch(future_box)
    ax.text(0.745, 0.555, r"Excluded Future Information ($> t$)", fontsize=11, fontweight='bold', color=RED_MAIN, ha='center', zorder=4)
    ax.text(0.745, 0.515, "Future Graph Information Blocked & Strictly Prohibited", fontsize=8.5, color=TEXT_MUTED, ha='center', zorder=4)

    future_items = [
        r"• Future Edges ($t' > t$): Strictly excluded from neighborhood construction.",
        r"• No Backward Flow: Zero information flow from future timestamps to $t$.",
        r"• Evaluation Protocol: Enforced identically across all model pipelines.",
        r"• Target Node $v$: Operates in isolated streaming temporal horizon."
    ]
    for i, item in enumerate(future_items):
        ax.text(0.55, 0.44 - i*0.05, item, fontsize=8.5, color=TEXT_COLOR, va='center', zorder=4)


    # Section 3: Universal Application across Model Configurations (Bottom Strip)
    draw_container(ax, 0.02, 0.015, 0.96, 0.17, title="3. Universal Application of Causal Protocol Across Evaluated Configurations", subtitle="",
                   bg_color=PANEL_BG, border_color=BORDER_COLOR, title_size=10.5, corner_radius=0.015)

    configs = [
        ("Fixed 1-Hop Pipeline", r"Restricted to 1-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("Fixed 2-Hop Pipeline", r"Restricted to 2-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("Fixed 3-Hop Pipeline", r"Restricted to 3-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("ACE (Adaptive Pipeline)", r"Dynamic hop routing over causal edges $\leq t$", TEAL_BORDER, TEAL_LIGHT)
    ]

    for i, (cfg_title, cfg_desc, bborder, bbg) in enumerate(configs):
        cx = 0.04 + i * 0.235
        draw_card(ax, cx, 0.03, 0.215, 0.10, title=cfg_title, text_lines=[cfg_desc],
                  bg_color=bbg, border_color=bborder, title_size=9, body_size=8)

    filepath = os.path.join('figures', 'temporal_protocol.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 2 to {filepath}")

# ==============================================================================
# FIGURE 3 — ACE WORKFLOW
# ==============================================================================
def create_figure_3():
    fig, ax = plt.subplots(figsize=(16, 10), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 3: Detailed ACE Decision & Routing Workflow",
               "Zero-Parameter Structural Complexity Score Calculation and Dynamic Threshold Routing Algorithm")

    # Block 1: Target Transaction Input (y: 0.86)
    draw_card(ax, 0.32, 0.86, 0.36, 0.065, title=r"Target Transaction Node $v$", 
              text_lines=[r"Timestamp $t$ (Causal Snapshot $G_{\leq t}$)"], bg_color='white', border_color=PRIMARY_DARK, title_size=10.5, body_size=8.5)

    draw_arrow(ax, (0.50, 0.86), (0.50, 0.815), color=PRIMARY_DARK)

    # Block 2: Causal 1-Hop Feature Normalization (y: 0.68)
    draw_card(ax, 0.15, 0.68, 0.70, 0.135, title="1. Causal 1-Hop Neighborhood Feature Normalization",
              text_lines=[
                  r"Extract immediate neighborhood $N_1(v)$ using causal edges $\leq t$",
                  r"Normalized Degree: $x_{\mathrm{degree}}(v) = \min\left(\frac{\mathrm{deg}(v)}{10}, 1\right)$",
                  r"1-Hop Density: $x_{\mathrm{density}}(v) = \mathrm{clustering\_coefficient}(v)$"
              ],
              bg_color=BLUE_LIGHT, border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=10.5, body_size=9)

    draw_arrow(ax, (0.50, 0.68), (0.50, 0.635), color=PRIMARY_DARK)

    # Block 3: Structural Complexity Score Formula (y: 0.49)
    draw_card(ax, 0.15, 0.49, 0.70, 0.145, title=r"2. Structural Complexity Score Calculation: $C(v)$",
              text_lines=[
                  r"$C(v) = 0.70 \cdot (1 - x_{\mathrm{degree}}(v)) + 0.30 \cdot (1 - x_{\mathrm{density}}(v))$",
                  "",
                  r"Theoretical Design Weights: $w_{\mathrm{deg}}=0.70, w_{\mathrm{dens}}=0.30$ (Zero Trainable Routing Parameters)"
              ],
              bg_color=TEAL_LIGHT, border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=11, body_size=9.2, linewidth=1.5)

    draw_arrow(ax, (0.50, 0.49), (0.50, 0.435), color=PRIMARY_DARK)

    # Block 4: Threshold Decision Branching (y: 0.22)
    draw_container(ax, 0.04, 0.22, 0.92, 0.215, title="3. Threshold-Based Hop Depth Routing",
                   subtitle=r"Thresholds derived from Training Set Percentiles ($T_1 = \mathrm{P40} = 0.86, T_2 = \mathrm{P70} = 0.93$) & Frozen prior to Val/Test Evaluation",
                   bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=10.5, subtitle_size=8.5)

    # Branch Cards inside Block 4
    draw_card(ax, 0.07, 0.245, 0.26, 0.10, title="Branch 1: 1-Hop Depth",
              text_lines=[r"$C(v) < 0.86$", "(Low Structural Complexity)"],
              bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=9.5, body_size=8.2)

    draw_card(ax, 0.37, 0.245, 0.26, 0.10, title="Branch 2: 2-Hop Depth",
              text_lines=[r"$0.86 \leq C(v) < 0.93$", "(Moderate Complexity)"],
              bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=9.5, body_size=8.2)

    draw_card(ax, 0.67, 0.245, 0.26, 0.10, title="Branch 3: 3-Hop Depth",
              text_lines=[r"$C(v) \geq 0.93$", "(High Structural Complexity)"],
              bg_color=PURPLE_LIGHT, border_color=PURPLE_BORDER, title_color=PURPLE_MAIN, title_size=9.5, body_size=8.2)

    # Arrows converging to Post-Expansion Truncation
    draw_arrow(ax, (0.20, 0.245), (0.35, 0.185), color=GREEN_MAIN, connectionstyle="arc3,rad=0.12")
    draw_arrow(ax, (0.50, 0.245), (0.50, 0.185), color=AMBER_MAIN)
    draw_arrow(ax, (0.80, 0.245), (0.65, 0.185), color=PURPLE_MAIN, connectionstyle="arc3,rad=-0.12")

    # Block 5: Neighborhood Expansion & Top-10 Degree Truncation (y: 0.08)
    draw_card(ax, 0.15, 0.08, 0.70, 0.10, title="4. Causal Expansion & Post-Expansion Top-10 Degree Truncation",
              text_lines=[
                  r"• Expand neighborhood to selected depth $k \in \{1, 2, 3\}$ using causal edges $\leq t$.",
                  r"• Post-Expansion Truncation: Restrict each node's neighborhood to Top-10 highest-degree neighbors to control hub expansion."
              ],
              bg_color='white', border_color=BORDER_COLOR, title_size=10, body_size=8.5)

    draw_arrow(ax, (0.50, 0.08), (0.50, 0.055), color=PRIMARY_DARK)

    # Block 6: Downstream GNN Fraud Prediction (y: 0.015)
    draw_card(ax, 0.22, 0.015, 0.56, 0.04, title="",
              text_lines=[r"Induced Local Subgraph $\longrightarrow$ Downstream GNN $\longrightarrow$ Fraud Prediction $\hat{y}_v$"],
              bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_size=10, body_size=9)

    filepath = os.path.join('figures', 'ace_workflow.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 3 to {filepath}")

if __name__ == '__main__':
    create_figure_1()
    create_figure_2()
    create_figure_3()
    
    # Copy to paper/figures/
    import shutil
    os.makedirs('paper/figures', exist_ok=True)
    for name in ['architecture.png', 'temporal_protocol.png', 'ace_workflow.png']:
        shutil.copy(os.path.join('figures', name), os.path.join('paper', 'figures', name))
    
    # Report dimensions & resolution
    print("\n--- Final PNG Resolution & Copy Report ---")
    for name in ['architecture.png', 'temporal_protocol.png', 'ace_workflow.png']:
        path = os.path.join('figures', name)
        with Image.open(path) as img:
            print(f"figures/{name}: {img.size[0]} x {img.size[1]} pixels (DPI: {img.info.get('dpi', (300, 300))})")
