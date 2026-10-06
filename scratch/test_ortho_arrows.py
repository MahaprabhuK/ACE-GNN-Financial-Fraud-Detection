import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch
import matplotlib.patches as patches

def draw_ortho_arrow(ax, start, end, label="", color="#0F172A", lw=1.6, mode='Z_horizontal', text_offset=(0,0)):
    x1, y1 = start
    x2, y2 = end
    
    if abs(x1 - x2) < 1e-4 or abs(y1 - y2) < 1e-4:
        # Straight vertical or horizontal arrow
        arrow = FancyArrowPatch(start, end, arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'Z_horizontal': # Horizontal -> Vertical -> Horizontal
        mid_x = (x1 + x2) / 2.0
        # Draw line segment 1: (x1, y1) to (mid_x, y1)
        ax.plot([x1, mid_x], [y1, y1], color=color, lw=lw, zorder=5)
        # Draw line segment 2: (mid_x, y1) to (mid_x, y2)
        ax.plot([mid_x, mid_x], [y1, y2], color=color, lw=lw, zorder=5)
        # Draw final arrow segment: (mid_x, y2) to (x2, y2)
        arrow = FancyArrowPatch((mid_x, y2), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'Z_vertical': # Vertical -> Horizontal -> Vertical
        mid_y = (y1 + y2) / 2.0
        # Draw line segment 1: (x1, y1) to (x1, mid_y)
        ax.plot([x1, x1], [y1, mid_y], color=color, lw=lw, zorder=5)
        # Draw line segment 2: (x1, mid_y) to (x2, mid_y)
        ax.plot([x1, x2], [mid_y, mid_y], color=color, lw=lw, zorder=5)
        # Draw final arrow segment: (x2, mid_y) to (x2, y2)
        arrow = FancyArrowPatch((x2, mid_y), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'L_hv': # Horizontal -> Vertical
        ax.plot([x1, x2], [y1, y1], color=color, lw=lw, zorder=5)
        arrow = FancyArrowPatch((x2, y1), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
    elif mode == 'L_vh': # Vertical -> Horizontal
        ax.plot([x1, x1], [y1, y2], color=color, lw=lw, zorder=5)
        arrow = FancyArrowPatch((x1, y2), (x2, y2), arrowstyle='-|>', mutation_scale=14,
                                color=color, linewidth=lw, zorder=5)
        ax.add_patch(arrow)
