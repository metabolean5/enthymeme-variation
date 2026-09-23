"""
fig learning_curve.{pdf,png} (paper Figure 1) — out-of-fold macro-F1 as a
function of training-pool size for three systems (text-only soft,
text-only hard, gated RST). Each size uses the repeated stratified
subsample runs (300, 600, 900) plus the full pool (1,334); the point is
the mean over draws and the band is the spread across draws.

Reads results/<run>/metrics.json (oof.macro_f1) for the subsample runs.
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"

INK = "#1a202c"; MUTED = "#718096"; GRID = "#e2e8f0"
SYSTEMS = [("textonly_esl", "#dd6b20", "text-only soft", "soft"),
           ("textonly_esl", "#6b46c1", "text-only hard", "hard"),
           ("gated_v9_fz6_esl_soft", "#2f855a", "gated RST", None)]
SIZES = [300, 600, 900, 1334]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42, "font.size": 8,
    "axes.labelsize": 8, "xtick.labelsize": 7.5, "ytick.labelsize": 7.5,
    "legend.fontsize": 7, "axes.linewidth": 0.6, "text.color": INK,
    "axes.edgecolor": INK, "xtick.color": INK, "ytick.color": INK,
})


def run_names(stem, regime, size):
    # subsample run naming: <arch>_ss<size>[d<k>]_esl_<regime>
    if size == 1334:
        base = "textonly_esl_" + regime if regime else stem
        return [base]
    if regime:                                # text-only soft/hard
        core = f"textonly_ss{size}"
        tails = ["", "d1", "d2", "d3"]
        return [f"{core}{t}_esl_{regime}" for t in tails]
    core = f"gated_v9_fz6_ss{size}"           # gated RST
    return [f"{core}{t}_esl_soft" for t in ["", "d1", "d2", "d3"]]


def oof_f1(run):
    path = f"{BASE}/results/{run}/metrics.json"
    if not os.path.exists(path):
        return None
    return json.load(open(path))["oof"]["macro_f1"]


def main():
    fig, ax = plt.subplots(figsize=(3.3, 2.3), dpi=300)
    fig.patch.set_facecolor("white"); ax.set_facecolor("white")
    for stem, color, label, regime in SYSTEMS:
        means, los, his, xs = [], [], [], []
        for s in SIZES:
            vals = [v for v in (oof_f1(r) for r in run_names(stem, regime, s))
                    if v is not None]
            if not vals:
                continue
            xs.append(s); means.append(np.mean(vals))
            los.append(np.min(vals)); his.append(np.max(vals))
        if not xs:
            continue
        ax.plot(xs, means, color=color, lw=1.3, marker="o", ms=3,
                label=label, zorder=3)
        ax.fill_between(xs, los, his, color=color, alpha=0.15, lw=0)
    ax.text(0.99, 0.97, "hard macro-F1  $\\uparrow$", transform=ax.transAxes,
            ha="right", va="top", fontsize=7, color=MUTED)
    ax.set_xlabel("training-pool size", labelpad=2)
    ax.set_ylabel("OOF macro-F1", labelpad=2)
    ax.set_xticks(SIZES)
    ax.tick_params(length=2, pad=1.5)
    ax.grid(axis="y", color=GRID, lw=0.4); ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)
    ax.legend(frameon=False, loc="lower right", handlelength=1.6)
    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/learning_curve.{ext}", bbox_inches="tight")
    print(f"saved {FIG}/learning_curve.pdf/.png")


if __name__ == "__main__":
    main()
