import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# Ensure output directory exists
os.makedirs('figures', exist_ok=True)

# Set global styles for crisp academic figures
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
    ax.text(0.5, 0.965, title, fontsize=16, fontweight='bold', ha='center', va='center', color=PRIMARY_DARK)
    ax.text(0.5, 0.93, subtitle, fontsize=11, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, style='italic')

def draw_box(ax, x, y, width, height, title="", subtitle="", bg_color=PANEL_BG, border_color=BORDER_COLOR, 
             title_color=PRIMARY_DARK, title_size=10.5, body_size=9, corner_radius=0.015, linestyle='-', linewidth=1.2):
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={corner_radius}",
                         facecolor=bg_color, edgecolor=border_color,
                         linewidth=linewidth, linestyle=linestyle, zorder=2)
    ax.add_patch(box)
    
    cx = x + width / 2.0
    cy = y + height / 2.0
    
    if title and subtitle:
        ax.text(cx, y + height - 0.025, title, fontsize=title_size, fontweight='bold', ha='center', va='top', color=title_color, zorder=3)
        ax.text(cx, y + height - 0.055, subtitle, fontsize=body_size, fontweight='normal', ha='center', va='top', color=TEXT_MUTED, zorder=3)
    elif title:
        ax.text(cx, cy, title, fontsize=title_size, fontweight='bold', ha='center', va='center', color=title_color, zorder=3)
    elif subtitle:
        ax.text(cx, cy, subtitle, fontsize=body_size, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, zorder=3)
        
    return box

def draw_arrow(ax, start, end, label="", color=BORDER_COLOR, style='-|>', lw=1.5, ls='-', connectionstyle="arc3,rad=0", text_offset=(0, 0)):
    arrow = FancyArrowPatch(start, end,
                            arrowstyle=style, mutation_scale=14,
                            color=color, linewidth=lw, linestyle=ls,
                            connectionstyle=connectionstyle, zorder=4)
    ax.add_patch(arrow)
    
    if label:
        mx = (start[0] + end[0]) / 2.0 + text_offset[0]
        my = (start[1] + end[1]) / 2.0 + text_offset[1]
        ax.text(mx, my, label, fontsize=8.5, fontweight='bold', color=color,
                ha='center', va='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.9), zorder=5)

# ==============================================================================
# FIGURE 1 — OVERALL ARCHITECTURE
# ==============================================================================
def create_figure_1():
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 1: Overall ACE-GNN System Architecture",
               "Adaptive Context Routing Pipeline for Temporal Financial Fraud Detection")

    # Outer Stage Containers
    # Stage 1: Input & Graph Pre-processing
    draw_box(ax, 0.02, 0.12, 0.17, 0.74, title="Stage 1: Input Graph Data", subtitle="Raw Temporal Transaction Network",
             bg_color='#FAFAFA', border_color=GRAY_BORDER, title_size=11, corner_radius=0.015)

    # Stage 2: ACE Routing Front-End (Highlighted Stage)
    draw_box(ax, 0.21, 0.12, 0.44, 0.74, title="Stage 2: ACE Context-Routing Front-End", 
             subtitle="External, Rule-Based Module (Zero Trainable Routing Parameters)",
             bg_color=TEAL_LIGHT, border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=11.5, corner_radius=0.015, linewidth=1.5)

    # Stage 3: GNN Model Backbone
    draw_box(ax, 0.67, 0.12, 0.17, 0.74, title="Stage 3: GNN Backbone", subtitle="Standard Unmodified Message Passing",
             bg_color=BLUE_LIGHT, border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=11, corner_radius=0.015, linewidth=1.5)

    # Stage 4: Output Prediction
    draw_box(ax, 0.86, 0.12, 0.12, 0.74, title="Stage 4: Inference", subtitle="Fraud Classification",
             bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=11, corner_radius=0.015)

    # Detailed Nodes inside Stage 1
    draw_box(ax, 0.035, 0.60, 0.14, 0.15, title="Transaction Graph", subtitle=r"Dynamic Graph $G_t=(V, E_t)$" + "\nElliptic Bitcoin Dataset",
             bg_color='white', border_color=BORDER_COLOR, title_size=10, body_size=8.5)
    draw_box(ax, 0.035, 0.30, 0.14, 0.15, title="Target Transaction", subtitle=r"Target Node $v$ at Timestamp $t$" + "\n" + r"Causal Horizon $\leq t$",
             bg_color='white', border_color=BORDER_COLOR, title_size=10, body_size=8.5)

    draw_arrow(ax, (0.105, 0.60), (0.105, 0.45), color=PRIMARY_DARK)

    # Arrow from Stage 1 to Stage 2
    draw_arrow(ax, (0.175, 0.375), (0.23, 0.375), label=r"Extract $N_1(v)$", color=PRIMARY_DARK, text_offset=(0, 0.03))

    # Detailed Nodes inside Stage 2 (ACE Module)
    # Box A: Structural Score Calculation
    draw_box(ax, 0.23, 0.25, 0.17, 0.50, title="Topology Structural Score", 
             subtitle=r"Calculates Structural Deficit" + "\n\n" +
                      r"$C(v) = 0.70(1 - x_{\mathrm{deg}})" + "\n" +
                      r"+ 0.30(1 - x_{\mathrm{dens}})$" + "\n\n" +
                      r"Fixed Design Weights:" + "\n" +
                      r"$w_{\mathrm{deg}}=0.70, w_{\mathrm{dens}}=0.30$",
             bg_color='white', border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=10.5, body_size=8.5)

    # Arrow from Score to Routing
    draw_arrow(ax, (0.40, 0.50), (0.43, 0.50), color=TEAL_MAIN)

    # Box B: Adaptive Context Depth Routing
    draw_box(ax, 0.43, 0.18, 0.20, 0.64, title="Adaptive Context Depth",
             subtitle="Key Research Variable: Dynamic Hop Selection",
             bg_color='white', border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=10.5, body_size=8.5)

    # 3 Hop Branch Boxes inside Routing
    draw_box(ax, 0.445, 0.60, 0.17, 0.12, title="1-Hop Context", subtitle=r"$C(v) < 0.86$ (P40)" + "\nLow Complexity / Fast",
             bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=9.5, body_size=8)
    
    draw_box(ax, 0.445, 0.44, 0.17, 0.12, title="2-Hop Context", subtitle=r"$0.86 \leq C(v) < 0.93$ (P70)" + "\nModerate Context Depth",
             bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=9.5, body_size=8)

    draw_box(ax, 0.445, 0.28, 0.17, 0.12, title="3-Hop Context", subtitle=r"$C(v) \geq 0.93$" + "\nHigh Complexity Context",
             bg_color=PURPLE_LIGHT, border_color=PURPLE_BORDER, title_color=PURPLE_MAIN, title_size=9.5, body_size=8)

    # Arrow to Subgraph Truncation
    draw_arrow(ax, (0.615, 0.66), (0.685, 0.66), color=GREEN_MAIN)
    draw_arrow(ax, (0.615, 0.50), (0.685, 0.50), color=AMBER_MAIN)
    draw_arrow(ax, (0.615, 0.34), (0.685, 0.34), color=PURPLE_MAIN)

    # Detailed Nodes inside Stage 3 (GNN Backbone)
    draw_box(ax, 0.685, 0.55, 0.14, 0.24, title="Local Subgraph Extraction", 
             subtitle=r"Causal Neighborhood" + "\n" + r"$N_k(v)$ at timestamp $t$" + "\n+\nTop-10 Degree Truncation\n(Limits hub expansion)",
             bg_color='white', border_color=BLUE_BORDER, title_size=9.5, body_size=8)

    draw_arrow(ax, (0.755, 0.55), (0.755, 0.44), color=BLUE_MAIN)

    draw_box(ax, 0.685, 0.20, 0.14, 0.24, title="GNN Backbone", 
             subtitle="Unmodified Models:\n- GCN\n- GraphSAGE\n- GAT\n\nForward Message Passing",
             bg_color='white', border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=10, body_size=8.5)

    # Arrow to Output Stage 4
    draw_arrow(ax, (0.825, 0.32), (0.875, 0.32), color=PRIMARY_DARK)

    # Stage 4 Nodes
    draw_box(ax, 0.875, 0.42, 0.09, 0.20, title="Fraud Prediction", 
             subtitle=r"Prob. Score $\hat{y}_v \in [0, 1]$" + "\n(Licensing / Fraud)",
             bg_color='white', border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=10, body_size=8.5)

    # Bottom Architectural Callout Notes (Visually distinguishing key points)
    callout_box = FancyBboxPatch((0.02, 0.02), 0.96, 0.07, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor='#F1F5F9', edgecolor=BORDER_COLOR, linewidth=1.0)
    ax.add_patch(callout_box)
    
    note_text = (
        "Key Architectural Distinctions:  1. ACE acts strictly as an external context-routing module; downstream GNN backbones (GCN, GraphSAGE, GAT) remain fully unmodified.\n"
        "2. Zero Trainable Routing Parameters: Structural scoring weights (0.70 degree / 0.30 density) are fixed theoretical design parameters.\n"
        "3. Research Variable: Adaptive hop-depth selection dynamically balances inference latency and neighborhood context per transaction."
    )
    ax.text(0.5, 0.055, note_text, fontsize=8.5, fontweight='bold', color=TEXT_COLOR, ha='center', va='center', linespacing=1.3)

    filepath = os.path.join('figures', 'architecture.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 1 to {filepath}")

# ==============================================================================
# FIGURE 2 — TEMPORAL / CAUSAL PROTOCOL
# ==============================================================================
def create_figure_2():
    fig, ax = plt.subplots(figsize=(15, 8.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 2: Causal Temporal Protocol and Zero-Lookahead Context Boundary",
               "Chronological Dataset Partitioning and Causal Information Isolation across All Evaluated Pipelines")

    # Section 1: Chronological Dataset Split Timeline (Top Half)
    draw_box(ax, 0.02, 0.66, 0.96, 0.22, title="1. Chronological Elliptic Dataset Partitioning (Timestamps 1–49)",
             bg_color=PANEL_BG, border_color=BORDER_COLOR, title_size=11, corner_radius=0.015)

    # Timeline Base Line
    ax.plot([0.05, 0.95], [0.73, 0.73], color=PRIMARY_DARK, lw=2.5, zorder=3)

    # Split Banners
    train_box = FancyBboxPatch((0.05, 0.75), 0.60, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                               facecolor=BLUE_LIGHT, edgecolor=BLUE_BORDER, lw=1.2, zorder=3)
    ax.add_patch(train_box)
    ax.text(0.35, 0.79, "Training Split: Timestamps 1–34 (29,894 Transactions)", fontsize=10, fontweight='bold', color=BLUE_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.35, 0.765, r"Threshold Calibration ($T_1=0.86, T_2=0.93$) & Model Weights Training", fontsize=8.5, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    val_box = FancyBboxPatch((0.66, 0.75), 0.12, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                             facecolor=AMBER_LIGHT, edgecolor=AMBER_BORDER, lw=1.2, zorder=3)
    ax.add_patch(val_box)
    ax.text(0.72, 0.79, "Validation: 35–40", fontsize=9.5, fontweight='bold', color=AMBER_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.72, 0.765, "Checkpoint Selection", fontsize=8, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    test_box = FancyBboxPatch((0.79, 0.75), 0.16, 0.08, boxstyle="round,pad=0,rounding_size=0.01",
                              facecolor=GREEN_LIGHT, edgecolor=GREEN_BORDER, lw=1.2, zorder=3)
    ax.add_patch(test_box)
    ax.text(0.87, 0.79, "Test: 41–49 (9,973 Labeled)", fontsize=9.5, fontweight='bold', color=GREEN_MAIN, ha='center', va='center', zorder=4)
    ax.text(0.87, 0.765, "Zero-Lookahead Evaluation", fontsize=8, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    # Tick marks on timeline
    ticks = [(0.05, "t=1"), (0.65, "t=34"), (0.78, "t=40"), (0.95, "t=49")]
    for tx, tlabel in ticks:
        ax.plot([tx, tx], [0.71, 0.75], color=PRIMARY_DARK, lw=2, zorder=4)
        ax.text(tx, 0.69, tlabel, fontsize=9, fontweight='bold', color=PRIMARY_DARK, ha='center', va='top', zorder=4)


    # Section 2: Zero-Lookahead Causal Horizon Diagram (Middle Left & Right)
    draw_box(ax, 0.02, 0.20, 0.96, 0.44, title="2. Zero-Lookahead Causal Boundary for Target Transaction at Timestamp t",
             bg_color='white', border_color=BORDER_COLOR, title_size=11, corner_radius=0.015)

    # Left Side: Available Causal History
    causal_box = FancyBboxPatch((0.04, 0.23), 0.43, 0.35, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor=GREEN_LIGHT, edgecolor=GREEN_BORDER, lw=1.5, zorder=3)
    ax.add_patch(causal_box)
    ax.text(0.255, 0.54, r"Available Causal Information ($\leq t$)", fontsize=11, fontweight='bold', color=GREEN_MAIN, ha='center', zorder=4)
    ax.text(0.255, 0.49, "Graph Context Construction Restricted to Past & Present Transactions", fontsize=9, color=TEXT_MUTED, ha='center', zorder=4)

    # Sub-bullets inside Causal Box
    causal_items = [
        r"• Neighborhood Expansion: Only edges with timestamp $\leq t$ are traversed.",
        r"• Degree & Density Calculation: Computed strictly on snapshot $G_{\leq t}$.",
        r"• Prevents Data Leakage: Realistic real-time transaction surveillance.",
        r"• Reference Graph: Uses sequential causal snapshots, not full future graph."
    ]
    for i, item in enumerate(causal_items):
        ax.text(0.06, 0.43 - i*0.05, item, fontsize=8.5, color=TEXT_COLOR, va='center', zorder=4)

    # Vertical Causal Wall (Barrier)
    ax.axvline(x=0.50, ymin=0.22, ymax=0.62, color=RED_MAIN, lw=3, ls='--', zorder=5)
    ax.text(0.50, 0.59, "STRICT CAUSAL BOUNDARY", fontsize=9, fontweight='bold', color=RED_MAIN, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.3', facecolor='white', edgecolor=RED_MAIN, lw=1.5), zorder=6)
    ax.text(0.50, 0.23, "No Future Edge Lookahead", fontsize=8.5, fontweight='bold', color=RED_MAIN, ha='center', va='top', zorder=6)

    # Right Side: Excluded Future Information
    future_box = FancyBboxPatch((0.53, 0.23), 0.43, 0.35, boxstyle="round,pad=0,rounding_size=0.01",
                                facecolor=RED_LIGHT, edgecolor=RED_BORDER, lw=1.5, zorder=3)
    ax.add_patch(future_box)
    ax.text(0.745, 0.54, r"Excluded Future Information ($> t$)", fontsize=11, fontweight='bold', color=RED_MAIN, ha='center', zorder=4)
    ax.text(0.745, 0.49, "Future Graph Information Blocked & Strictly Prohibited", fontsize=9, color=TEXT_MUTED, ha='center', zorder=4)

    future_items = [
        r"• Future Edges ($t' > t$): Strictly excluded from neighborhood construction.",
        r"• No Backward Flow: Zero information flow from future timestamps to $t$.",
        r"• Evaluation Protocol: Enforced identically across all model pipelines.",
        r"• Target Node $v$: Operates in isolated streaming temporal horizon."
    ]
    for i, item in enumerate(future_items):
        ax.text(0.55, 0.43 - i*0.05, item, fontsize=8.5, color=TEXT_COLOR, va='center', zorder=4)


    # Section 3: Universal Application across Model Configurations (Bottom Strip)
    draw_box(ax, 0.02, 0.02, 0.96, 0.16, title="3. Universal Application of Causal Protocol Across Evaluated Configurations",
             bg_color=PANEL_BG, border_color=BORDER_COLOR, title_size=10.5, corner_radius=0.015)

    configs = [
        ("Fixed 1-Hop Pipeline", r"Restricted to 1-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("Fixed 2-Hop Pipeline", r"Restricted to 2-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("Fixed 3-Hop Pipeline", r"Restricted to 3-hop causal edges $\leq t$", BLUE_BORDER, BLUE_LIGHT),
        ("ACE (Adaptive Pipeline)", r"Dynamic hop routing over causal edges $\leq t$", TEAL_BORDER, TEAL_LIGHT)
    ]

    for i, (cfg_title, cfg_desc, bborder, bbg) in enumerate(configs):
        cx = 0.04 + i * 0.235
        draw_box(ax, cx, 0.035, 0.215, 0.09, title=cfg_title, subtitle=cfg_desc,
                 bg_color=bbg, border_color=bborder, title_size=9, body_size=7.8)

    filepath = os.path.join('figures', 'temporal_protocol.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 2 to {filepath}")

# ==============================================================================
# FIGURE 3 — ACE WORKFLOW
# ==============================================================================
def create_figure_3():
    fig, ax = plt.subplots(figsize=(15, 9.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    
    add_header(ax, "Figure 3: Detailed ACE Decision & Routing Workflow",
               "Zero-Parameter Structural Complexity Score Calculation and Dynamic Threshold Routing Algorithm")

    # Flowchart Blocks Layout (Top to Bottom grid)
    # Block 1: Target Transaction Input
    draw_box(ax, 0.35, 0.85, 0.30, 0.07, title=r"Target Transaction Node $v$", 
             subtitle=r"Timestamp $t$ (Causal Snapshot $G_{\leq t}$)", bg_color='white', border_color=PRIMARY_DARK, title_size=10.5)

    draw_arrow(ax, (0.50, 0.85), (0.50, 0.80), color=PRIMARY_DARK)

    # Block 2: Causal 1-Hop Extraction & Local Metric Computation
    draw_box(ax, 0.20, 0.67, 0.60, 0.13, title="1. Causal 1-Hop Neighborhood Feature Normalization",
             subtitle=r"Extract immediate neighborhood $N_1(v)$ using causal edges $\leq t$" + "\n" +
                      r"Normalized Degree: $x_{\mathrm{degree}}(v) = \min\left(\frac{\mathrm{deg}(v)}{10}, 1\right)$" + "\n" +
                      r"1-Hop Density: $x_{\mathrm{density}}(v) = \mathrm{clustering\_coefficient}(v)$",
             bg_color=BLUE_LIGHT, border_color=BLUE_BORDER, title_color=BLUE_MAIN, title_size=10.5, body_size=9)

    draw_arrow(ax, (0.50, 0.67), (0.50, 0.62), color=PRIMARY_DARK)

    # Block 3: Structural Complexity Score Formula
    draw_box(ax, 0.15, 0.48, 0.70, 0.14, title=r"2. Structural Complexity Score Calculation: $C(v)$",
             subtitle=r"$C(v) = 0.70 \cdot (1 - x_{\mathrm{degree}}(v)) + 0.30 \cdot (1 - x_{\mathrm{density}}(v))$" + "\n\n" +
                      r"Theoretical Design Weights: $w_{\mathrm{deg}}=0.70, w_{\mathrm{dens}}=0.30$ (Zero Trainable Routing Parameters)",
             bg_color=TEAL_LIGHT, border_color=TEAL_BORDER, title_color=TEAL_MAIN, title_size=11, body_size=9.2, linewidth=1.5)

    draw_arrow(ax, (0.50, 0.48), (0.50, 0.43), color=PRIMARY_DARK)

    # Block 4: Threshold Decision Branching (3 Branches)
    draw_box(ax, 0.05, 0.28, 0.90, 0.15, title="3. Threshold-Based Hop Depth Routing",
             subtitle=r"Thresholds derived from Training Set Percentiles ($T_1 = \mathrm{P40} = 0.86, T_2 = \mathrm{P70} = 0.93$) & Frozen prior to Val/Test",
             bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=10.5, body_size=8.5)

    # Branch Boxes
    draw_box(ax, 0.08, 0.295, 0.25, 0.085, title="Branch 1: 1-Hop Depth", subtitle=r"$C(v) < 0.86$" + "\n(Low Structural Complexity)",
             bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=9.5, body_size=8)
    
    draw_box(ax, 0.375, 0.295, 0.25, 0.085, title="Branch 2: 2-Hop Depth", subtitle=r"$0.86 \leq C(v) < 0.93$" + "\n(Moderate Complexity)",
             bg_color=AMBER_LIGHT, border_color=AMBER_BORDER, title_color=AMBER_MAIN, title_size=9.5, body_size=8)

    draw_box(ax, 0.67, 0.295, 0.25, 0.085, title="Branch 3: 3-Hop Depth", subtitle=r"$C(v) \geq 0.93$" + "\n(High Structural Complexity)",
             bg_color=PURPLE_LIGHT, border_color=PURPLE_BORDER, title_color=PURPLE_MAIN, title_size=9.5, body_size=8)

    # Arrows converging to Post-Expansion Truncation
    draw_arrow(ax, (0.205, 0.295), (0.35, 0.21), color=GREEN_MAIN, connectionstyle="arc3,rad=0.15")
    draw_arrow(ax, (0.50, 0.295), (0.50, 0.21), color=AMBER_MAIN)
    draw_arrow(ax, (0.795, 0.295), (0.65, 0.21), color=PURPLE_MAIN, connectionstyle="arc3,rad=-0.15")

    # Block 5: Neighborhood Expansion & Top-10 Degree Truncation
    draw_box(ax, 0.15, 0.11, 0.70, 0.10, title="4. Causal Expansion & Post-Expansion Top-10 Degree Truncation",
             subtitle=r"• Expand neighborhood to selected depth $k \in \{1, 2, 3\}$ using causal edges $\leq t$." + "\n" +
                      r"• Post-Expansion Truncation: Restrict each node's neighborhood to Top-10 highest-degree neighbors to control hub expansion.",
             bg_color='white', border_color=BORDER_COLOR, title_size=10, body_size=8.5)

    draw_arrow(ax, (0.50, 0.11), (0.50, 0.065), color=PRIMARY_DARK)

    # Block 6: Downstream GNN Fraud Prediction
    draw_box(ax, 0.25, 0.015, 0.50, 0.05, title=r"Induced Local Subgraph $\longrightarrow$ Downstream GNN $\longrightarrow$ Fraud Prediction $\hat{y}_v$",
             subtitle="", bg_color=GREEN_LIGHT, border_color=GREEN_BORDER, title_color=GREEN_MAIN, title_size=10, body_size=8)

    filepath = os.path.join('figures', 'ace_workflow.png')
    plt.savefig(filepath, dpi=300, bbox_inches='tight', facecolor=BG_COLOR)
    plt.close()
    print(f"Saved Figure 3 to {filepath}")

if __name__ == '__main__':
    create_figure_1()
    create_figure_2()
    create_figure_3()
    
    # Report dimensions & resolution
    print("\n--- PNG Resolution Report ---")
    for name in ['architecture.png', 'temporal_protocol.png', 'ace_workflow.png']:
        path = os.path.join('figures', name)
        with Image.open(path) as img:
            print(f"{name}: {img.size[0]} x {img.size[1]} pixels (DPI: {img.info.get('dpi', (300, 300))})")
