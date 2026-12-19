#!/usr/bin/env python3
"""Draw the architecture comparison figure (Tempus-style baseline vs. GenCohort-Compiler)."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "figures" / "architecture_flowchart.png"

plt.rcParams["font.family"] = "DejaVu Sans"

W, H = 13.0, 9.6
fig = plt.figure(figsize=(W, H), dpi=300)
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, W)
ax.set_ylim(0, H)
ax.axis("off")
fig.patch.set_facecolor("white")

INK = "#1B2430"
MUTED = "#4A5568"
RED = "#B23A2E"
RED_BG = "#FDF1EF"
RED_EDGE = "#E0A198"
TEAL = "#0F6E67"
TEAL_BG = "#EAF6F4"
TEAL_EDGE = "#86C5BD"
NAVY = "#1F3A5F"
AMBER = "#9A6700"
AMBER_BG = "#FFF6E0"
AMBER_EDGE = "#E3C27A"


def panel(y, h, face, edge):
    ax.add_patch(FancyBboxPatch((0.25, y), W - 0.5, h, boxstyle="round,pad=0,rounding_size=0.2",
                                facecolor=face, edgecolor=edge, linewidth=1.8, zorder=1))


def box(x, y, w, h, title, lines, face, edge, title_color, caption=None, caption_color=None):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.14",
                                facecolor=face, edgecolor=edge, linewidth=2.2, zorder=2))
    cx = x + w / 2
    t = ax.text(cx, y + h - 0.36, title, ha="center", va="center", fontsize=20,
                fontweight="bold", color=title_color, zorder=3)
    fig.canvas.draw()
    bb = t.get_window_extent(fig.canvas.get_renderer())
    max_px = (w - 0.30) * fig.dpi
    if bb.width > max_px:
        t.set_fontsize(20 * max_px / bb.width)
    n = len(lines)
    body_top = y + h - 0.78
    body_bottom = y + (0.62 if caption else 0.26)
    mid = (body_top + body_bottom) / 2
    step = 0.36
    ys = [mid + (n - 1) * step / 2 - i * step for i in range(n)]
    for yy, line in zip(ys, lines):
        ax.text(cx, yy, line, ha="center", va="center", fontsize=16, color=INK, zorder=3)
    if caption:
        ax.text(cx, y + 0.30, caption, ha="center", va="center", fontsize=15.5,
                fontweight="bold", color=caption_color, zorder=3)


def arrow(x0, y0, x1, y1, color, lw=3.2):
    ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>", mutation_scale=28,
                                 linewidth=lw, color=color, shrinkA=0, shrinkB=0, zorder=4))


# Title
ax.text(W / 2, H - 0.42, "From natural-language query to oncology cohort", ha="center", va="center",
        fontsize=28, fontweight="bold", color=INK)
ax.text(W / 2, H - 0.92, "Tempus-style parallel per-filter baseline  vs.  GenCohort-Compiler",
        ha="center", va="center", fontsize=19, color=MUTED)

# ---------------- Baseline panel ----------------
panel(5.25, 3.12, "#FFFBFB", RED_EDGE)
ax.text(0.55, 8.02, "Tempus-style baseline: independent parallel filters", ha="left", va="center",
        fontsize=21, fontweight="bold", color=RED)

by, bh, bw = 5.48, 1.95, 2.60
xs = [0.55, 3.72, 6.89, 10.06]
box(xs[0], by, bw, bh, "Query", ["Natural-language", "cohort query"], "white", "#9AA5B1", NAVY)
box(xs[1], by, bw, bh, "8 parallel filters", ["Each filter extracted", "on its own, without", "seeing the others"],
    RED_BG, RED_EDGE, RED, caption="Cross-filter bleed", caption_color=RED)
box(xs[2], by, bw, bh, "Logic grouper", ["Separate step that", "combines filters into", "boolean logic"],
    RED_BG, RED_EDGE, RED, caption="Weak OR / NOT scope", caption_color=RED)
box(xs[3], by, bw, bh, "Naive JOIN SQL", ["JOIN across 1-to-many", "tables,  !=  used", "for negation"],
    RED_BG, RED_EDGE, RED, caption="Negation bug", caption_color=RED)
for i in range(3):
    arrow(xs[i] + bw + 0.05, by + bh / 2, xs[i + 1] - 0.05, by + bh / 2, RED)

# ---------------- Compiler panel ----------------
panel(0.22, 4.78, "#F8FCFB", TEAL_EDGE)
ax.text(0.55, 4.64, "GenCohort-Compiler: grounded, arbitrated, execution-verified", ha="left", va="center",
        fontsize=21, fontweight="bold", color=TEAL)

ch, bw2 = 1.72, 2.78
xs2 = [0.55, 3.66, 6.77, 9.88]
top_y = 2.66
bot_y = 0.50

box(xs2[0], top_y, bw2, ch, "Scope gate", ["Rejects out-of-scope", "queries before any", "filter is emitted"],
    AMBER_BG, AMBER_EDGE, AMBER)
box(xs2[1], top_y, bw2, ch, "Ontology grounding", ["OncoTree diagnoses,", "HGNC gene aliases,", "RxNorm drugs, assays"],
    TEAL_BG, TEAL_EDGE, TEAL)
box(xs2[2], top_y, bw2, ch, "Span arbitration", ["All filters resolved", "together; overlapping", "spans disambiguated"],
    TEAL_BG, TEAL_EDGE, TEAL)
box(xs2[3], top_y, bw2, ch, "Scoped boolean AST", ["Category-scoped OR", "and governed NOT", "over the filters"],
    TEAL_BG, TEAL_EDGE, TEAL)
for i in range(3):
    arrow(xs2[i] + bw2 + 0.04, top_y + ch / 2, xs2[i + 1] - 0.04, top_y + ch / 2, TEAL)

box(xs2[3], bot_y, bw2, ch, "Patient-grain SQL", ["Correlated EXISTS /", "NOT EXISTS per", "patient, no fan-out"],
    TEAL_BG, TEAL_EDGE, TEAL)
box(xs2[2], bot_y, bw2, ch, "DuckDB verification", ["Dry-run execution", "plus catalog and", "empty-cohort checks"],
    TEAL_BG, TEAL_EDGE, TEAL)
box(xs2[1], bot_y, bw2, ch, "Cohort patient set", ["Verified patients", "returned for the", "query"],
    "#E3F0FA", "#8FB8DA", NAVY)

cx_right = xs2[3] + bw2 / 2
arrow(cx_right, top_y - 0.04, cx_right, bot_y + ch + 0.04, TEAL)
arrow(xs2[3] - 0.04, bot_y + ch / 2, xs2[2] + bw2 + 0.04, bot_y + ch / 2, TEAL)
arrow(xs2[2] - 0.04, bot_y + ch / 2, xs2[1] + bw2 + 0.04, bot_y + ch / 2, TEAL)

fig.savefig(OUT, dpi=300, facecolor="white")
print("Wrote", OUT)
