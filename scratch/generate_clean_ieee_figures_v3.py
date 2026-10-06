import os
import shutil
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as patches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
from PIL import Image

# Ensure output directories exist
os.makedirs('figures', exist_ok=True)
os.makedirs('paper/figures', exist_ok=True)

# Set global matplotlib parameters for clean IEEE style
plt.rcParams['font.sans-serif'] = 'Arial'
plt.rcParams['font.family'] = 'sans-serif'
plt.rcParams['mathtext.fontset'] = 'dejavusans'

# Academic Color Palette (Minimalist, high contrast, clean)
BG_COLOR = '#FFFFFF'
TEXT_DARK = '#0F172A'      # Deep charcoal
TEXT_MUTED = '#475569'     # Slate gray

# Block fill & border colors
COLOR_NEUTRAL_BG = '#F8FAFC'
COLOR_NEUTRAL_BORDER = '#94A3B8'

COLOR_BLUE_BG = '#EFF6FF'
COLOR_BLUE_BORDER = '#2563EB'
COLOR_BLUE_TEXT = '#1D4ED8'

COLOR_TEAL_BG = '#F0FDFA'
COLOR_TEAL_BORDER = '#0D9488'
COLOR_TEAL_TEXT = '#0F766E'

COLOR_GREEN_BG = '#F0FDF4'
COLOR_GREEN_BORDER = '#16A34A'
COLOR_GREEN_TEXT = '#15803D'

COLOR_AMBER_BG = '#FFFBEB'
COLOR_AMBER_BORDER = '#D97706'
COLOR_AMBER_TEXT = '#B45309'

COLOR_PURPLE_BG = '#F5F3FF'
COLOR_PURPLE_BORDER = '#7C3AED'
COLOR_PURPLE_TEXT = '#6D28D9'

COLOR_RED_BG = '#FEF2F2'
COLOR_RED_BORDER = '#DC2626'
COLOR_RED_TEXT = '#B91C1C'

def setup_canvas():
    fig, ax = plt.subplots(figsize=(12, 6.75), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    return fig, ax

def draw_node(ax, x, y, width, height, label="", sublabel="", bg_color=COLOR_NEUTRAL_BG, 
              border_color=COLOR_NEUTRAL_BORDER, text_color=TEXT_DARK, title_size=11, body_size=9.5, 
              corner_radius=0.02, linewidth=1.5, linestyle='-'):
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={corner_radius}",
                         facecolor=bg_color, edgecolor=border_color,
                         linewidth=linewidth, linestyle=linestyle, zorder=3)
    ax.add_patch(box)
    
    cx = x + width / 2.0
    cy = y + height / 2.0
    
    if label and sublabel:
        # Measure multi-line sublabel height to center properly
        sub_lines = sublabel.split('\n')
        # Title at top, sublabel spaced below
        ax.text(cx, y + height - 0.025, label, fontsize=title_size, fontweight='bold', ha='center', va='top', color=text_color, zorder=4)
        ax.text(cx, y + height - 0.075, sublabel, fontsize=body_size, fontweight='normal', ha='center', va='top', color=TEXT_MUTED, zorder=4)
    elif label:
        ax.text(cx, cy, label, fontsize=title_size, fontweight='bold', ha='center', va='center', color=text_color, zorder=4)
    elif sublabel:
        ax.text(cx, cy, sublabel, fontsize=body_size, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, zorder=4)
    return box

def draw_arrow(ax, start, end, label="", color=TEXT_DARK, style='-|>', lw=1.8, ls='-', connectionstyle="arc3,rad=0", text_offset=(0, 0)):
    arrow = FancyArrowPatch(start, end,
                            arrowstyle=style, mutation_scale=16,
                            color=color, linewidth=lw, linestyle=ls,
                            connectionstyle=connectionstyle, zorder=5)
    ax.add_patch(arrow)
    
    if label:
        mx = (start[0] + end[0]) / 2.0 + text_offset[0]
        my = (start[1] + end[1]) / 2.0 + text_offset[1]
        ax.text(mx, my, label, fontsize=9.5, fontweight='bold', color=color,
                ha='center', va='center', bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor='none', alpha=0.95), zorder=6)

def save_canvas(fig, filename):
    filepath = os.path.join('figures', filename)
    paper_filepath = os.path.join('paper', 'figures', filename)
    
    # Save trimmed
    fig.savefig(filepath, dpi=300, bbox_inches='tight', pad_inches=0.25, facecolor=BG_COLOR)
    plt.close(fig)
    
    # Resize strictly to 2400 x 1350 px
    with Image.open(filepath) as img:
        resized_img = img.resize((2400, 1350), Image.Resampling.LANCZOS)
        resized_img.save(filepath, format='PNG', dpi=(300, 300), optimize=True)
        resized_img.save(paper_filepath, format='PNG', dpi=(300, 300), optimize=True)
    print(f"Saved {filename} (Canvas: 2400 x 1350 px @ 300 DPI)")

# ==============================================================================
# FIGURE 1 — OVERALL ARCHITECTURE (figures/architecture.png)
# ==============================================================================
def create_figure_1():
    fig, ax = setup_canvas()

    # Stage background containers for visual grouping (No headers/titles)
    # Stage 2: ACE Module Grouping
    ace_bg = FancyBboxPatch((0.24, 0.08), 0.38, 0.84, boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor=COLOR_TEAL_BG, edgecolor=COLOR_TEAL_BORDER, linewidth=1.6, linestyle='--', zorder=1)
    ax.add_patch(ace_bg)
    ax.text(0.43, 0.865, "ACE Context Routing Stage", fontsize=11.5, fontweight='bold', color=COLOR_TEAL_TEXT, ha='center', zorder=2)

    # Stage 3: Downstream GNN Grouping
    gnn_bg = FancyBboxPatch((0.65, 0.08), 0.20, 0.84, boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor=COLOR_BLUE_BG, edgecolor=COLOR_BLUE_BORDER, linewidth=1.6, linestyle='--', zorder=1)
    ax.add_patch(gnn_bg)
    ax.text(0.75, 0.865, "Downstream GNN", fontsize=11.5, fontweight='bold', color=COLOR_BLUE_TEXT, ha='center', zorder=2)

    # Flow Nodes
    # 1. Transaction Graph
    draw_node(ax, 0.02, 0.65, 0.18, 0.16, label="Transaction Graph", sublabel=r"$G_t = (V, E_t)$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=11.5, body_size=9.5)

    # 2. Target Transaction
    draw_node(ax, 0.02, 0.35, 0.18, 0.16, label="Target Transaction", sublabel=r"Node $v$ at time $t$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=11.5, body_size=9.5)
    draw_arrow(ax, (0.11, 0.65), (0.11, 0.51), color=TEXT_DARK)

    # Arrow to ACE
    draw_arrow(ax, (0.20, 0.43), (0.26, 0.43), label=r"$N_1(v)$", color=TEXT_DARK, text_offset=(0, 0.045))

    # 3. Structural Score (ACE)
    draw_node(ax, 0.26, 0.28, 0.15, 0.30, label="Structural Score",
              sublabel="Degree Deficit\n+\nLocal Density\nDeficit",
              bg_color='white', border_color=COLOR_TEAL_BORDER, text_color=COLOR_TEAL_TEXT, title_size=11, body_size=9.0)

    draw_arrow(ax, (0.41, 0.43), (0.44, 0.43), color=COLOR_TEAL_TEXT)

    # 4. Adaptive Context Depth (1-hop, 2-hop, 3-hop)
    draw_node(ax, 0.44, 0.61, 0.15, 0.14, label="1-Hop Context", sublabel="Low Complexity",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=11, body_size=9)

    draw_node(ax, 0.44, 0.36, 0.15, 0.14, label="2-Hop Context", sublabel="Moderate Complexity",
              bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER, text_color=COLOR_AMBER_TEXT, title_size=11, body_size=9)

    draw_node(ax, 0.44, 0.11, 0.15, 0.14, label="3-Hop Context", sublabel="High Complexity",
              bg_color=COLOR_PURPLE_BG, border_color=COLOR_PURPLE_BORDER, text_color=COLOR_PURPLE_TEXT, title_size=11, body_size=9)

    # Arrows from Adaptive Context to Causal Truncated Subgraph
    draw_arrow(ax, (0.59, 0.68), (0.67, 0.68), color=COLOR_GREEN_BORDER)
    draw_arrow(ax, (0.59, 0.43), (0.67, 0.43), color=COLOR_AMBER_BORDER)
    draw_arrow(ax, (0.59, 0.18), (0.67, 0.18), color=COLOR_PURPLE_BORDER)

    # 5. Causal Top-10 Truncated Subgraph
    draw_node(ax, 0.67, 0.49, 0.16, 0.26, label="Causal Local Subgraph",
              sublabel=r"Extract $N_k(v) \leq t$" + "\n+\nTop-10 Degree\nTruncation",
              bg_color='white', border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=10.5, body_size=8.5)

    draw_arrow(ax, (0.75, 0.49), (0.75, 0.37), color=COLOR_BLUE_BORDER)

    # 6. GNN Backbone
    draw_node(ax, 0.67, 0.12, 0.16, 0.25, label="GNN Backbone",
              sublabel="Unmodified:\nGCN / GraphSAGE / GAT",
              bg_color='white', border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=11, body_size=9.0)

    draw_arrow(ax, (0.83, 0.245), (0.87, 0.245), color=TEXT_DARK)

    # 7. Fraud Prediction
    draw_node(ax, 0.87, 0.15, 0.11, 0.62, label="Fraud\nPrediction", sublabel=r"Prob. $\hat{y}_v$",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=11.5, body_size=9.5)

    save_canvas(fig, 'architecture.png')

# ==============================================================================
# FIGURE 2 — TEMPORAL PROTOCOL (figures/temporal_protocol.png)
# ==============================================================================
def create_figure_2():
    fig, ax = setup_canvas()

    # Top Section: Simple Chronological Timeline (Timestamps 1-49)
    # Timeline bar line
    ax.plot([0.08, 0.92], [0.80, 0.80], color=TEXT_DARK, lw=2.5, zorder=3)

    # Banners
    train_box = FancyBboxPatch((0.08, 0.82), 0.54, 0.11, boxstyle="round,pad=0,rounding_size=0.015",
                               facecolor=COLOR_BLUE_BG, edgecolor=COLOR_BLUE_BORDER, lw=1.6, zorder=3)
    ax.add_patch(train_box)
    ax.text(0.35, 0.89, "TRAIN", fontsize=11.5, fontweight='bold', color=COLOR_BLUE_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.35, 0.845, "Timestamps 1 — 34", fontsize=9.5, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    val_box = FancyBboxPatch((0.63, 0.82), 0.12, 0.11, boxstyle="round,pad=0,rounding_size=0.015",
                             facecolor=COLOR_AMBER_BG, edgecolor=COLOR_AMBER_BORDER, lw=1.6, zorder=3)
    ax.add_patch(val_box)
    ax.text(0.69, 0.89, "VAL", fontsize=11.5, fontweight='bold', color=COLOR_AMBER_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.69, 0.845, "35 — 40", fontsize=9.5, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    test_box = FancyBboxPatch((0.76, 0.82), 0.16, 0.11, boxstyle="round,pad=0,rounding_size=0.015",
                              facecolor=COLOR_GREEN_BG, edgecolor=COLOR_GREEN_BORDER, lw=1.6, zorder=3)
    ax.add_patch(test_box)
    ax.text(0.84, 0.89, "TEST", fontsize=11.5, fontweight='bold', color=COLOR_GREEN_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.84, 0.845, "41 — 49", fontsize=9.5, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    # Timeline ticks
    for tx, tlabel in [(0.08, "1"), (0.62, "34"), (0.75, "40"), (0.92, "49")]:
        ax.plot([tx, tx], [0.77, 0.83], color=TEXT_DARK, lw=2, zorder=4)
        ax.text(tx, 0.74, tlabel, fontsize=10.5, fontweight='bold', color=TEXT_DARK, ha='center', va='top', zorder=4)


    # Middle Section: Target Transaction Causal Boundary
    # Left Box: Available Causal Context (<= t)
    causal_box = FancyBboxPatch((0.08, 0.32), 0.38, 0.33, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=COLOR_GREEN_BG, edgecolor=COLOR_GREEN_BORDER, lw=2.0, zorder=3)
    ax.add_patch(causal_box)
    ax.text(0.27, 0.57, r"Causal Context $\leq t$", fontsize=12.5, fontweight='bold', color=COLOR_GREEN_TEXT, ha='center', zorder=4)
    ax.text(0.27, 0.49, "AVAILABLE", fontsize=11.5, fontweight='bold', color=COLOR_GREEN_BORDER, ha='center', zorder=4)
    ax.text(0.27, 0.40, r"Past & Present Edges ($\leq t$)", fontsize=9.5, color=TEXT_MUTED, ha='center', zorder=4)

    # Center Barrier Line at t
    ax.axvline(x=0.50, ymin=0.30, ymax=0.67, color=COLOR_RED_BORDER, lw=3.2, ls='--', zorder=5)
    ax.text(0.50, 0.63, "Timestamp t", fontsize=11, fontweight='bold', color=TEXT_DARK, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=TEXT_DARK, lw=1.4), zorder=6)

    # Right Box: Excluded Future Information (> t)
    future_box = FancyBboxPatch((0.54, 0.32), 0.38, 0.33, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=COLOR_RED_BG, edgecolor=COLOR_RED_BORDER, lw=2.0, zorder=3)
    ax.add_patch(future_box)
    ax.text(0.73, 0.57, r"Future Information $> t$", fontsize=12.5, fontweight='bold', color=COLOR_RED_TEXT, ha='center', zorder=4)
    ax.text(0.73, 0.49, "EXCLUDED  [X]", fontsize=11.5, fontweight='bold', color=COLOR_RED_TEXT, ha='center', zorder=4)
    ax.text(0.73, 0.40, r"Future Edges ($> t$) Prohibited", fontsize=9.5, color=TEXT_MUTED, ha='center', zorder=4)


    # Bottom Section: Small label and links showing same boundary applies to all models
    ax.text(0.50, 0.20, "Same causal boundary applies to:", fontsize=10.5, fontweight='bold', color=TEXT_MUTED, ha='center', zorder=4)

    models = ["Fixed-1-hop", "Fixed-2-hop", "Fixed-3-hop", "ACE"]
    for i, mname in enumerate(models):
        mx = 0.10 + i * 0.225
        mcolor = COLOR_TEAL_BORDER if mname == "ACE" else COLOR_BLUE_BORDER
        mbg = COLOR_TEAL_BG if mname == "ACE" else COLOR_BLUE_BG
        mfontcolor = COLOR_TEAL_TEXT if mname == "ACE" else COLOR_BLUE_TEXT
        draw_node(ax, mx, 0.05, 0.19, 0.11, label=mname, bg_color=mbg, border_color=mcolor, text_color=mfontcolor, title_size=10.5)

    save_canvas(fig, 'temporal_protocol.png')

# ==============================================================================
# FIGURE 3 — ACE WORKFLOW (figures/ace_workflow.png)
# ==============================================================================
def create_figure_3():
    fig, ax = setup_canvas()

    # Flow Nodes from Top to Bottom
    # 1. Target Transaction
    draw_node(ax, 0.32, 0.87, 0.36, 0.08, label="Target Transaction", sublabel=r"Node $v$ at timestamp $t$", bg_color='white', border_color=TEXT_DARK, title_size=11.5, body_size=9.5)
    draw_arrow(ax, (0.50, 0.87), (0.50, 0.82), color=TEXT_DARK)

    # 2. Causal 1-hop Neighborhood
    draw_node(ax, 0.28, 0.74, 0.44, 0.08, label=r"Causal 1-Hop Neighborhood $N_1(v)$", sublabel=r"Edges $\leq t$",
              bg_color=COLOR_BLUE_BG, border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=11.5, body_size=9.5)
    draw_arrow(ax, (0.50, 0.74), (0.50, 0.69), color=TEXT_DARK)

    # 3. Structural Score Computation Box
    draw_node(ax, 0.12, 0.54, 0.76, 0.15, label=r"Structural Score  $C(v)$",
              sublabel=r"$C(v) = 0.70(1 - x_{\mathrm{degree}}) + 0.30(1 - x_{\mathrm{density}})$" + "\n" +
                       r"$x_{\mathrm{degree}} = \min(\mathrm{deg}(v)/10, 1) \quad | \quad x_{\mathrm{density}} = \mathrm{density}(v)$",
              bg_color=COLOR_TEAL_BG, border_color=COLOR_TEAL_BORDER, text_color=COLOR_TEAL_TEXT, title_size=11.5, body_size=9.5, linewidth=1.8)

    # Decision Branching Box
    draw_arrow(ax, (0.50, 0.54), (0.50, 0.48), color=TEXT_DARK)

    # 3 Decision Branches
    draw_node(ax, 0.08, 0.36, 0.26, 0.12, label="1-Hop", sublabel=r"$C(v) < 0.86$ ($T_1$)",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=11, body_size=9.0)

    draw_node(ax, 0.37, 0.36, 0.26, 0.12, label="2-Hop", sublabel=r"$0.86 \leq C(v) < 0.93$",
              bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER, text_color=COLOR_AMBER_TEXT, title_size=11, body_size=9.0)

    draw_node(ax, 0.66, 0.36, 0.26, 0.12, label="3-Hop", sublabel=r"$C(v) \geq 0.93$ ($T_2$)",
              bg_color=COLOR_PURPLE_BG, border_color=COLOR_PURPLE_BORDER, text_color=COLOR_PURPLE_TEXT, title_size=11, body_size=9.0)

    # Arrows converging to Causal Neighborhood Expansion
    draw_arrow(ax, (0.21, 0.36), (0.36, 0.27), color=COLOR_GREEN_BORDER, connectionstyle="arc3,rad=0.12")
    draw_arrow(ax, (0.50, 0.36), (0.50, 0.27), color=COLOR_AMBER_BORDER)
    draw_arrow(ax, (0.79, 0.36), (0.64, 0.27), color=COLOR_PURPLE_BORDER, connectionstyle="arc3,rad=-0.12")

    # 4. Causal Neighborhood Expansion
    draw_node(ax, 0.22, 0.20, 0.56, 0.07, label="Causal Neighborhood Expansion", sublabel=r"Expand selected $k$-hop using edges $\leq t$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=9.0)

    draw_arrow(ax, (0.50, 0.20), (0.50, 0.15), color=TEXT_DARK)

    # 5. Top-10 Degree Truncation
    draw_node(ax, 0.22, 0.08, 0.56, 0.07, label="Top-10 Degree Truncation", sublabel="Applied post-expansion on neighbor nodes",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=9.0)

    draw_arrow(ax, (0.50, 0.08), (0.50, 0.04), color=TEXT_DARK)

    # 6. Final Flow Strip (Induced Local Subgraph -> GNN -> Fraud Prediction)
    draw_node(ax, 0.12, 0.005, 0.76, 0.035, label=r"Local Subgraph $\longrightarrow$ Downstream GNN $\longrightarrow$ Fraud Prediction $\hat{y}_v$",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=10.0)

    save_canvas(fig, 'ace_workflow.png')

if __name__ == '__main__':
    create_figure_1()
    create_figure_2()
    create_figure_3()
    
    # Final Verification
    print("\n--- PNG Specification Verification Report ---")
    for name in ['architecture.png', 'temporal_protocol.png', 'ace_workflow.png']:
        path = os.path.join('figures', name)
        with Image.open(path) as img:
            w, h = img.size
            dpi = img.info.get('dpi', (300, 300))
            assert (w, h) == (2400, 1350), f"Incorrect canvas size: {w}x{h}"
            print(f"[OK] figures/{name}: {w} x {h} px (Exact 16:9 Canvas) | DPI: {dpi[0]}x{dpi[1]}")
