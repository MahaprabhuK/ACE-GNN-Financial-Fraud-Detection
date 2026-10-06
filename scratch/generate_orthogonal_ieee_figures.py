import os
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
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
COLOR_NEUTRAL_BORDER = '#64748B'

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
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=300)
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis('off')
    fig.patch.set_facecolor(BG_COLOR)
    fig.subplots_adjust(left=0, right=1, top=1, bottom=0)
    return fig, ax

def draw_node(ax, x, y, width, height, label="", sublabel="", bg_color=COLOR_NEUTRAL_BG, 
              border_color=COLOR_NEUTRAL_BORDER, text_color=TEXT_DARK, title_size=10, body_size=8.5, 
              corner_radius=0.02, linewidth=1.4, linestyle='-'):
    box = FancyBboxPatch((x, y), width, height,
                         boxstyle=f"round,pad=0,rounding_size={corner_radius}",
                         facecolor=bg_color, edgecolor=border_color,
                         linewidth=linewidth, linestyle=linestyle, zorder=3)
    ax.add_patch(box)
    
    cx = x + width / 2.0
    
    if label and sublabel:
        sub_lines = sublabel.count('\n') + 1
        if sub_lines >= 3:
            title_y = y + height * 0.78
            sub_y = y + height * 0.36
        elif sub_lines == 2:
            title_y = y + height * 0.72
            sub_y = y + height * 0.36
        else:
            title_y = y + height * 0.66
            sub_y = y + height * 0.34
            
        ax.text(cx, title_y, label, fontsize=title_size, fontweight='bold', ha='center', va='center', color=text_color, zorder=4)
        ax.text(cx, sub_y, sublabel, fontsize=body_size, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, zorder=4)
    elif label:
        cy = y + height / 2.0
        ax.text(cx, cy, label, fontsize=title_size, fontweight='bold', ha='center', va='center', color=text_color, zorder=4)
    elif sublabel:
        cy = y + height / 2.0
        ax.text(cx, cy, sublabel, fontsize=body_size, fontweight='normal', ha='center', va='center', color=TEXT_MUTED, zorder=4)
    return box

def draw_ortho_arrow(ax, start, end, label="", color=TEXT_DARK, lw=1.5, mode='straight', mid_pos=0.5, text_offset=(0, 0)):
    x1, y1 = start
    x2, y2 = end
    
    if abs(x1 - x2) < 1e-4 or abs(y1 - y2) < 1e-4 or mode == 'straight':
        arrow = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'Z_horizontal': # Horizontal -> Vertical -> Horizontal
        mid_x = x1 + (x2 - x1) * mid_pos
        ax.plot([x1, mid_x], [y1, y1], color=color, lw=lw, zorder=5)
        ax.plot([mid_x, mid_x], [y1, y2], color=color, lw=lw, zorder=5)
        arrow = FancyArrowPatch((mid_x, y2), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'Z_vertical': # Vertical -> Horizontal -> Vertical
        mid_y = y1 + (y2 - y1) * mid_pos
        ax.plot([x1, x1], [y1, mid_y], color=color, lw=lw, zorder=5)
        ax.plot([x1, x2], [mid_y, mid_y], color=color, lw=lw, zorder=5)
        arrow = FancyArrowPatch((x2, mid_y), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
        
    if label:
        mx = (start[0] + end[0]) / 2.0 + text_offset[0]
        my = (start[1] + end[1]) / 2.0 + text_offset[1]
        ax.text(mx, my, label, fontsize=9.0, fontweight='bold', color=color,
                ha='center', va='center', bbox=dict(boxstyle='round,pad=0.2', facecolor='white', edgecolor='none', alpha=0.95), zorder=6)

def save_canvas(fig, filename):
    filepath = os.path.join('figures', filename)
    paper_filepath = os.path.join('paper', 'figures', filename)
    
    fig.savefig(filepath, dpi=300, facecolor=BG_COLOR)
    plt.close(fig)
    
    with Image.open(filepath) as img:
        img.save(filepath, format='PNG', dpi=(300, 300), optimize=True)
        img.save(paper_filepath, format='PNG', dpi=(300, 300), optimize=True)
    print(f"Saved {filename} (Exact 2400 x 1350 px @ 300 DPI)")

# ==============================================================================
# FIGURE 1 — OVERALL ARCHITECTURE (figures/architecture.png)
# ==============================================================================
def create_figure_1():
    fig, ax = setup_canvas()

    # Stage background containers
    ace_bg = FancyBboxPatch((0.23, 0.05), 0.37, 0.88, boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor=COLOR_TEAL_BG, edgecolor=COLOR_TEAL_BORDER, linewidth=1.5, linestyle='--', zorder=1)
    ax.add_patch(ace_bg)
    ax.text(0.415, 0.885, "ACE Context Routing Stage", fontsize=11, fontweight='bold', color=COLOR_TEAL_TEXT, ha='center', zorder=2)

    gnn_bg = FancyBboxPatch((0.63, 0.05), 0.21, 0.88, boxstyle="round,pad=0,rounding_size=0.02",
                            facecolor=COLOR_BLUE_BG, edgecolor=COLOR_BLUE_BORDER, linewidth=1.5, linestyle='--', zorder=1)
    ax.add_patch(gnn_bg)
    ax.text(0.735, 0.885, "Downstream GNN", fontsize=11, fontweight='bold', color=COLOR_BLUE_TEXT, ha='center', zorder=2)

    # Nodes
    # 1. Transaction Graph
    draw_node(ax, 0.02, 0.58, 0.18, 0.18, label="Transaction Graph", sublabel=r"$G_t = (V, E_t)$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=9.0)

    # 2. Target Transaction
    draw_node(ax, 0.02, 0.22, 0.18, 0.18, label="Target Transaction", sublabel=r"Node $v$ at time $t$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=9.0)
    draw_ortho_arrow(ax, (0.11, 0.58), (0.11, 0.40), color=TEXT_DARK)

    # Arrow to ACE
    draw_ortho_arrow(ax, (0.20, 0.31), (0.25, 0.31), label=r"$N_1(v)$", color=TEXT_DARK, text_offset=(0, 0.04))

    # 3. Structural Score (ACE)
    draw_node(ax, 0.25, 0.18, 0.14, 0.26, label="Structural Score",
              sublabel="Degree Deficit\n+\nLocal Density",
              bg_color='white', border_color=COLOR_TEAL_BORDER, text_color=COLOR_TEAL_TEXT, title_size=10, body_size=8.5)

    # Orthogonal Arrows from Structural Score to Hops
    draw_ortho_arrow(ax, (0.39, 0.36), (0.43, 0.71), color=COLOR_TEAL_TEXT, mode='Z_horizontal', mid_pos=0.5)
    draw_ortho_arrow(ax, (0.39, 0.31), (0.43, 0.445), color=COLOR_TEAL_TEXT, mode='Z_horizontal', mid_pos=0.5)
    draw_ortho_arrow(ax, (0.39, 0.26), (0.43, 0.18), color=COLOR_TEAL_TEXT, mode='Z_horizontal', mid_pos=0.5)

    # 4. Hop Contexts
    draw_node(ax, 0.43, 0.63, 0.15, 0.16, label="1-Hop Context", sublabel="Low Complexity",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=10, body_size=8.5)

    draw_node(ax, 0.43, 0.365, 0.15, 0.16, label="2-Hop Context", sublabel="Moderate Complexity",
              bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER, text_color=COLOR_AMBER_TEXT, title_size=10, body_size=8.5)

    draw_node(ax, 0.43, 0.10, 0.15, 0.16, label="3-Hop Context", sublabel="High Complexity",
              bg_color=COLOR_PURPLE_BG, border_color=COLOR_PURPLE_BORDER, text_color=COLOR_PURPLE_TEXT, title_size=10, body_size=8.5)

    # Orthogonal Arrows from Hop Contexts to Causal Local Subgraph
    draw_ortho_arrow(ax, (0.58, 0.71), (0.645, 0.62), color=COLOR_GREEN_BORDER, mode='Z_horizontal', mid_pos=0.5)
    draw_ortho_arrow(ax, (0.58, 0.445), (0.645, 0.56), color=COLOR_AMBER_BORDER, mode='Z_horizontal', mid_pos=0.5)
    draw_ortho_arrow(ax, (0.58, 0.18), (0.645, 0.50), color=COLOR_PURPLE_BORDER, mode='Z_horizontal', mid_pos=0.5)

    # 5. Causal Local Subgraph
    draw_node(ax, 0.645, 0.44, 0.18, 0.26, label="Causal Subgraph",
              sublabel=r"Extract $N_k(v) \leq t$" + "\n+\nTop-10 Degree\nTruncation",
              bg_color='white', border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=10, body_size=8.5)

    draw_ortho_arrow(ax, (0.735, 0.44), (0.735, 0.34), color=COLOR_BLUE_BORDER)

    # 6. GNN Backbone
    draw_node(ax, 0.645, 0.10, 0.18, 0.24, label="GNN Backbone",
              sublabel="Unmodified:\nGCN / GraphSAGE / GAT",
              bg_color='white', border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=10, body_size=8.5)

    draw_ortho_arrow(ax, (0.825, 0.22), (0.87, 0.22), color=TEXT_DARK)

    # 7. Fraud Prediction
    draw_node(ax, 0.87, 0.10, 0.10, 0.78, label="Fraud\nPrediction", sublabel=r"Prob. $\hat{y}_v$",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=10.5, body_size=8.5)

    save_canvas(fig, 'architecture.png')

# ==============================================================================
# FIGURE 2 — TEMPORAL PROTOCOL (figures/temporal_protocol.png)
# ==============================================================================
def create_figure_2():
    fig, ax = setup_canvas()

    # Timeline bar
    ax.plot([0.08, 0.92], [0.80, 0.80], color=TEXT_DARK, lw=2.2, zorder=3)

    # Banners
    train_box = FancyBboxPatch((0.08, 0.82), 0.52, 0.12, boxstyle="round,pad=0,rounding_size=0.015",
                               facecolor=COLOR_BLUE_BG, edgecolor=COLOR_BLUE_BORDER, lw=1.5, zorder=3)
    ax.add_patch(train_box)
    ax.text(0.34, 0.89, "TRAIN", fontsize=11, fontweight='bold', color=COLOR_BLUE_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.34, 0.845, "Timestamps 1 — 34", fontsize=9, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    val_box = FancyBboxPatch((0.62, 0.82), 0.12, 0.12, boxstyle="round,pad=0,rounding_size=0.015",
                             facecolor=COLOR_AMBER_BG, edgecolor=COLOR_AMBER_BORDER, lw=1.5, zorder=3)
    ax.add_patch(val_box)
    ax.text(0.68, 0.89, "VAL", fontsize=11, fontweight='bold', color=COLOR_AMBER_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.68, 0.845, "35 — 40", fontsize=9, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    test_box = FancyBboxPatch((0.76, 0.82), 0.16, 0.12, boxstyle="round,pad=0,rounding_size=0.015",
                              facecolor=COLOR_GREEN_BG, edgecolor=COLOR_GREEN_BORDER, lw=1.5, zorder=3)
    ax.add_patch(test_box)
    ax.text(0.84, 0.89, "TEST", fontsize=11, fontweight='bold', color=COLOR_GREEN_TEXT, ha='center', va='center', zorder=4)
    ax.text(0.84, 0.845, "41 — 49", fontsize=9, color=TEXT_MUTED, ha='center', va='center', zorder=4)

    # Ticks
    for tx, tlabel in [(0.08, "1"), (0.60, "34"), (0.74, "40"), (0.92, "49")]:
        ax.plot([tx, tx], [0.77, 0.83], color=TEXT_DARK, lw=2, zorder=4)
        ax.text(tx, 0.73, tlabel, fontsize=10, fontweight='bold', color=TEXT_DARK, ha='center', va='top', zorder=4)

    # Middle Causal Split
    causal_box = FancyBboxPatch((0.08, 0.32), 0.38, 0.32, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=COLOR_GREEN_BG, edgecolor=COLOR_GREEN_BORDER, lw=1.8, zorder=3)
    ax.add_patch(causal_box)
    ax.text(0.27, 0.55, r"Causal Context $\leq t$", fontsize=12, fontweight='bold', color=COLOR_GREEN_TEXT, ha='center', zorder=4)
    ax.text(0.27, 0.47, "AVAILABLE", fontsize=11, fontweight='bold', color=COLOR_GREEN_BORDER, ha='center', zorder=4)
    ax.text(0.27, 0.39, r"Past & Present Edges ($\leq t$)", fontsize=9, color=TEXT_MUTED, ha='center', zorder=4)

    # Barrier line
    ax.axvline(x=0.50, ymin=0.30, ymax=0.66, color=COLOR_RED_BORDER, lw=3.0, ls='--', zorder=5)
    ax.text(0.50, 0.61, "Timestamp t", fontsize=10.5, fontweight='bold', color=TEXT_DARK, ha='center', va='bottom',
            bbox=dict(boxstyle='round,pad=0.25', facecolor='white', edgecolor=TEXT_DARK, lw=1.4), zorder=6)

    future_box = FancyBboxPatch((0.54, 0.32), 0.38, 0.32, boxstyle="round,pad=0,rounding_size=0.02",
                                facecolor=COLOR_RED_BG, edgecolor=COLOR_RED_BORDER, lw=1.8, zorder=3)
    ax.add_patch(future_box)
    ax.text(0.73, 0.55, r"Future Information $> t$", fontsize=12, fontweight='bold', color=COLOR_RED_TEXT, ha='center', zorder=4)
    ax.text(0.73, 0.47, "EXCLUDED  [X]", fontsize=11, fontweight='bold', color=COLOR_RED_TEXT, ha='center', zorder=4)
    ax.text(0.73, 0.39, r"Future Edges ($> t$) Prohibited", fontsize=9, color=TEXT_MUTED, ha='center', zorder=4)

    # Bottom Model Badges
    ax.text(0.50, 0.20, "Same causal boundary applies to:", fontsize=10, fontweight='bold', color=TEXT_MUTED, ha='center', zorder=4)

    models = ["Fixed-1-hop", "Fixed-2-hop", "Fixed-3-hop", "ACE"]
    for i, mname in enumerate(models):
        mx = 0.08 + i * 0.225
        mcolor = COLOR_TEAL_BORDER if mname == "ACE" else COLOR_BLUE_BORDER
        mbg = COLOR_TEAL_BG if mname == "ACE" else COLOR_BLUE_BG
        mfontcolor = COLOR_TEAL_TEXT if mname == "ACE" else COLOR_BLUE_TEXT
        draw_node(ax, mx, 0.05, 0.19, 0.11, label=mname, bg_color=mbg, border_color=mcolor, text_color=mfontcolor, title_size=10)

    save_canvas(fig, 'temporal_protocol.png')

# ==============================================================================
# FIGURE 3 — ACE WORKFLOW (figures/ace_workflow.png)
# ==============================================================================
def create_figure_3():
    fig, ax = setup_canvas()

    # Flowchart Nodes
    # 1. Target Transaction
    draw_node(ax, 0.28, 0.85, 0.44, 0.10, label="Target Transaction", sublabel=r"Node $v$ at timestamp $t$", bg_color='white', border_color=TEXT_DARK, title_size=11, body_size=9)
    draw_ortho_arrow(ax, (0.50, 0.85), (0.50, 0.81), color=TEXT_DARK)

    # 2. Causal 1-hop Neighborhood
    draw_node(ax, 0.22, 0.71, 0.56, 0.10, label=r"Causal 1-Hop Neighborhood $N_1(v)$", sublabel=r"Edges $\leq t$",
              bg_color=COLOR_BLUE_BG, border_color=COLOR_BLUE_BORDER, text_color=COLOR_BLUE_TEXT, title_size=11, body_size=9)
    draw_ortho_arrow(ax, (0.50, 0.71), (0.50, 0.67), color=TEXT_DARK)

    # 3. Structural Score Box
    draw_node(ax, 0.10, 0.49, 0.80, 0.18, label=r"Structural Score  $C(v)$",
              sublabel=r"$C(v) = 0.70(1 - x_{\mathrm{degree}}) + 0.30(1 - x_{\mathrm{density}})$" + "\n" +
                       r"$x_{\mathrm{degree}} = \min(\mathrm{deg}(v)/10, 1) \quad | \quad x_{\mathrm{density}} = \mathrm{density}(v)$",
              bg_color=COLOR_TEAL_BG, border_color=COLOR_TEAL_BORDER, text_color=COLOR_TEAL_TEXT, title_size=11, body_size=9, linewidth=1.6)

    # 3 Parallel Straight Vertical Arrows coming out of Structural Score Box into 1-Hop, 2-Hop, 3-Hop
    draw_ortho_arrow(ax, (0.21, 0.49), (0.21, 0.44), color=COLOR_GREEN_BORDER)
    draw_ortho_arrow(ax, (0.50, 0.49), (0.50, 0.44), color=COLOR_AMBER_BORDER)
    draw_ortho_arrow(ax, (0.79, 0.49), (0.79, 0.44), color=COLOR_PURPLE_BORDER)

    # 3 Decision Branches
    draw_node(ax, 0.08, 0.31, 0.26, 0.13, label="1-Hop Context", sublabel=r"$C(v) < 0.86$ ($T_1$)",
              bg_color=COLOR_GREEN_BG, border_color=COLOR_GREEN_BORDER, text_color=COLOR_GREEN_TEXT, title_size=10.5, body_size=8.5)

    draw_node(ax, 0.37, 0.31, 0.26, 0.13, label="2-Hop Context", sublabel=r"$0.86 \leq C(v) < 0.93$",
              bg_color=COLOR_AMBER_BG, border_color=COLOR_AMBER_BORDER, text_color=COLOR_AMBER_TEXT, title_size=10.5, body_size=8.5)

    draw_node(ax, 0.66, 0.31, 0.26, 0.13, label="3-Hop Context", sublabel=r"$C(v) \geq 0.93$ ($T_2$)",
              bg_color=COLOR_PURPLE_BG, border_color=COLOR_PURPLE_BORDER, text_color=COLOR_PURPLE_TEXT, title_size=10.5, body_size=8.5)

    # Orthogonal Arrows from 3 Decision Branches to Causal Neighborhood Expansion
    draw_ortho_arrow(ax, (0.21, 0.31), (0.35, 0.24), color=COLOR_GREEN_BORDER, mode='Z_vertical', mid_pos=0.5)
    draw_ortho_arrow(ax, (0.50, 0.31), (0.50, 0.24), color=COLOR_AMBER_BORDER)
    draw_ortho_arrow(ax, (0.79, 0.31), (0.65, 0.24), color=COLOR_PURPLE_BORDER, mode='Z_vertical', mid_pos=0.5)

    # 4. Causal Neighborhood Expansion
    draw_node(ax, 0.18, 0.15, 0.64, 0.09, label="Causal Neighborhood Expansion", sublabel=r"Expand selected $k$-hop using edges $\leq t$",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=8.5)

    draw_ortho_arrow(ax, (0.50, 0.15), (0.50, 0.11), color=TEXT_DARK)

    # 5. Top-10 Degree Truncation
    draw_node(ax, 0.18, 0.02, 0.64, 0.09, label="Top-10 Degree Truncation", sublabel="Applied post-expansion on neighbor nodes",
              bg_color='white', border_color=COLOR_NEUTRAL_BORDER, title_size=10.5, body_size=8.5)

    save_canvas(fig, 'ace_workflow.png')

if __name__ == '__main__':
    create_figure_1()
    create_figure_2()
    create_figure_3()
