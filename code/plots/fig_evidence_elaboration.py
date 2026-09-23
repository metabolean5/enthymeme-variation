"""
fig evidence_elaboration.{pdf,png} (Final/figures/) — the elaboration /
evidence mix-up on tweet [196] (2/5 contested, where-failure dp6):
left, what the parser annotates (bare juxtaposition -> ELABORATION,
mere continuation); right, what the annotators reconstruct (the same
junction read as EVIDENCE, which requires supplying the unstated
warrant P2). The warrant IS what upgrades the juxtaposition from
elaboration to evidence: missing premise and relation label are one
object seen from two sides.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

INK = "#1a202c"
MUTED = "#718096"
BLUE = "#2b6cb0"
ORANGE = "#dd6b20"
GREEN = "#276749"
RED = "#c53030"
BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 7,
    "text.color": INK,
})


def box(ax, x, y, w, h, label, fc="#edf2f7", ec=MUTED, fs=6.2, lc=INK,
        ls="-"):
    ax.add_patch(FancyBboxPatch((x, y), w, h,
                                boxstyle="round,pad=0.03",
                                fc=fc, ec=ec, lw=.8, linestyle=ls))
    ax.text(x + w / 2, y + h / 2, label, ha="center", va="center",
            fontsize=fs, color=lc)


def edge(ax, x1, y1, x2, y2, color=MUTED, ls="-"):
    ax.plot([x1, x2], [y1, y2], color=color, lw=.9, ls=ls, zorder=1)


def main():
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.5), dpi=300)
    fig.patch.set_facecolor("white")

    E1 = ("“Bill Gates invested in the\nMonkey Pox vaccine at\n"
          "Bavarian Nordic”")
    E2 = ("“He knows in advance what\nviruses are going to hit\n"
          "the world”")

    # ---------- left: parser reading ----------
    ax = axes[0]
    ax.set_title("what the parser sees", fontsize=7.5, pad=3)
    ax.scatter([1.7], [2.05], s=60, c=BLUE, zorder=3)
    ax.text(1.7, 2.22, "elaboration", fontsize=7, color=BLUE,
            ha="center", fontstyle="italic")
    edge(ax, 1.7, 2.05, 0.85, 1.45)
    edge(ax, 1.7, 2.05, 2.55, 1.45)
    box(ax, 0.15, 0.95, 1.4, 0.5, E1)
    box(ax, 1.85, 0.95, 1.4, 0.5, E2)
    ax.text(0.85, 1.55, "nucleus", fontsize=5.8, color=MUTED,
            ha="center")
    ax.text(2.55, 1.55, "satellite", fontsize=5.8, color=MUTED,
            ha="center")
    ax.text(1.7, 0.72, "no connective at the junction (asyndeton):",
            ha="center", fontsize=6, color=MUTED)
    ax.text(1.7, 0.52, "the second span “merely adds detail” "
            "→ continuation, no argument", ha="center", fontsize=6,
            color=MUTED)
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0.35, 2.45)
    ax.axis("off")

    # ---------- right: annotators' reading ----------
    ax = axes[1]
    ax.set_title("what the annotators reconstruct", fontsize=7.5, pad=3)
    ax.scatter([1.7], [2.05], s=60, c=GREEN, zorder=3)
    ax.text(1.7, 2.22, "evidence", fontsize=7, color=GREEN,
            ha="center", fontstyle="italic", fontweight="bold")
    edge(ax, 1.7, 2.05, 0.75, 1.45, color=GREEN)
    edge(ax, 1.7, 2.05, 2.65, 1.45, color=GREEN)
    box(ax, 0.08, 0.95, 1.35, 0.5,
        "P1 (stated)\n\u201cGates invested in the\nMonkey Pox vaccine\u201d",
        fs=5.8)
    box(ax, 1.97, 0.95, 1.35, 0.5,
        "C (stated)\n\u201cHe knows in advance\nwhat viruses will hit\u201d",
        fs=5.8)
    ax.text(0.72, 1.55, "evidence", fontsize=5.8, color=GREEN,
            ha="center")
    ax.text(2.68, 1.55, "claim", fontsize=5.8, color=GREEN, ha="center")
    box(ax, 0.55, 0.14, 2.3, 0.44,
        "P2 (implicit warrant): whoever invests in a\nvaccine just "
        "before its outbreak had foreknowledge",
        fc="white", ec=RED, ls="--", fs=5.8, lc=RED)
    ax.add_patch(FancyArrowPatch((1.7, 0.58), (1.7, 1.92),
                                 arrowstyle="-|>", mutation_scale=8,
                                 color=RED, lw=1.0, ls="--",
                                 shrinkA=1, shrinkB=3, zorder=2))
    ax.text(1.78, 0.76, "accepting P2 upgrades\nthe junction to evidence",
            fontsize=5.6, color=RED, ha="left", va="center")
    ax.set_xlim(0, 3.4)
    ax.set_ylim(0.02, 2.45)
    ax.axis("off")

    fig.suptitle("[196]  “Imagine that Bill Gates invested in the "
                 "Monkey Pox vaccine at Bavarian Nordic — Wow — He "
                 "knows in advance what viruses are going to hit the "
                 "world — Imagine that”   (2/5 votes)",
                 fontsize=6.4, y=1.02)
    fig.tight_layout(pad=0.4)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/evidence_elaboration.{ext}",
                    bbox_inches="tight")
    print(f"saved {FIG}/evidence_elaboration.pdf/.png")


if __name__ == "__main__":
    main()
