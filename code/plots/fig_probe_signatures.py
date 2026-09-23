"""
fig probe_signatures.{pdf,png} (Final/figures/) — layer-12 fine-tuning
shift of binary discourse SIGNATURES (configurational predicates derived
from the discourse profiles): probe-AUC delta, fine-tuned vs pretrained,
from the delta-scan files (delta_scan{,2}_results.csv). Green =
promoted, red = demoted; gray band = random-signature floor (max |drift|
of the 8 random signatures); dashed marker = the label itself (ceiling).
"""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"

INK = "#1a202c"
MUTED = "#718096"
GRID = "#e2e8f0"
GAIN = "#276749"
LOSS = "#c53030"

SHOW = [  # (concept key, display label)
    ("sig:contrast_eval", "contrast $\\wedge$ evaluation"),
    ("rst:evaluation", "evaluation present"),
    ("sig:attr_expl_pair", "attribution $\\wedge$ explanation"),
    ("sig:enth_signature", "stance configurations (disjunction)"),
    ("rst:attribution", "attribution present"),
    ("dis:genuine", "contested $\\wedge$ compact self-contained tree"),
    ("rst:elaboration", "elaboration present"),
    ("rst:high_asyndeton", "high asyndeton"),
    ("rst:embedded_joint", "embedded joint"),
    ("trope:multi(>=2)", "multiple tropes"),
    ("trope:any", "any trope present"),
]

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def main():
    d = pd.concat([pd.read_csv(f"{BASE}/results/repackaged/{f}")
                   for f in ["delta_scan_results.csv",
                             "delta_scan2_results.csv"]])
    d = d[d.layer == 12].set_index("concept")
    floor = d.loc[[c for c in d.index if c.startswith("rand:")],
                  "delta"].abs().max()
    label_d = d.loc["REF:label", "delta"]

    rows = [(lab, d.loc[key, "delta"]) for key, lab in SHOW]
    rows.sort(key=lambda r: r[1])

    fig, ax = plt.subplots(figsize=(3.4, 2.7), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axvspan(-floor, floor, color=GRID, alpha=0.55, zorder=0)
    ax.text(0, len(rows) - 0.25, "random-signature\nfloor", ha="center",
            va="top", fontsize=5.8, color=MUTED)
    ax.axvline(0, color=MUTED, lw=0.8, zorder=1)
    ax.axvline(label_d, color=INK, lw=0.8, ls="--", zorder=1)
    ax.text(label_d, len(rows) - 0.25, "the label\nitself", ha="center",
            va="top", fontsize=5.8, color=INK)

    for y, (lab, v) in enumerate(rows):
        c = GAIN if v >= 0 else LOSS
        ax.plot([0, v], [y, y], color=c, lw=2.0,
                solid_capstyle="round", zorder=3)
        ax.scatter([v], [y], s=20, c=c, zorder=4)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([lab for lab, _ in rows], fontsize=7.5)
    ax.set_xlabel("$\\Delta$ probe macro-F1 at layer 12\n"
                  "fine-tuned vs. pretrained", labelpad=3)
    ax.set_ylim(-0.6, len(rows) - 0.2)
    ax.tick_params(length=2, pad=1.5)
    ax.tick_params(axis="y", length=0)
    ax.grid(axis="x", color=GRID, lw=0.4)
    ax.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        ax.spines[sp].set_visible(False)
    ax.spines["bottom"].set_color(MUTED)

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/probe_signatures.{ext}", bbox_inches="tight")
    print(f"saved {FIG}/probe_signatures.pdf/.png "
          f"(floor {floor:.3f}, label {label_d:.3f})")


if __name__ == "__main__":
    main()
