"""
fig_f1_blindspot.{pdf,png} — why hard F1 is not enough on this task.

One panel: the six annotator vote-fraction bands (0/5 .. 5/5) as horizontal
strips; x = the model's honest OOF probability of enthymeme
(textonly_esl_soft, 5-fold CV, results/textonly_esl_soft/oof_predictions.csv).
Each tweet is a jittered point colored by whether the paper's canonical F1
counts it correct (the tuned per-fold `pred` column vs the majority label).
Thick line + box = band median and IQR. Dashed line at 0.5; shaded band =
the range of the tuned per-fold thresholds (0.50-0.60).

Consensus bands sit clearly on one side; the contested bands (2/5, 3/5)
huddle around the threshold and blue/orange interleave: F1 is near
coin-flip exactly where the annotators split. Prints all caption numbers.
Real data only; deterministic jitter (seed 7).
"""

import os
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
OUT = f"{BASE}/results/repackaged/figures"

INK = "#1a202c"
MUTED = "#718096"
GRID = "#e2e8f0"
BLUE = "#2b6cb0"    # counted correct by canonical F1
ORANGE = "#dd6b20"  # counted an error

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 7, "axes.labelsize": 7, "xtick.labelsize": 6.5,
    "ytick.labelsize": 6.5, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def main():
    d = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                    dtype={"id": str})
    assert len(d) == 1334 and d["p_enth"].between(0, 1).all()
    d["correct"] = (d["pred"] == d["hard"]).astype(int)

    m = json.load(open(f"{BASE}/results/textonly_esl_soft/metrics.json"))
    fold_ts = [f["threshold"] for f in m["folds"]]

    bands = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    labels = ["0/5", "1/5", "2/5", "3/5", "4/5", "5/5"]

    print("n per vote band:")
    print(d["p_soft"].value_counts().sort_index().to_string())

    stats = []
    for b in bands:
        s = d[d["p_soft"] == b]
        stats.append({
            "band": f"{int(b * 5)}/5", "n": len(s),
            "mean_dist_to_0.5": round((s["p_enth"] - 0.5).abs().mean(), 3),
            "frac_correct": round(s["correct"].mean(), 3),
            "median_p": round(s["p_enth"].median(), 3),
            "iqr": (round(s["p_enth"].quantile(.25), 3),
                    round(s["p_enth"].quantile(.75), 3)),
        })
    print("\nper-band stats:")
    for r in stats:
        print(r)

    err = d[d["correct"] == 0]
    contested_share = err["p_soft"].isin([0.4, 0.6]).mean()
    near_share = err["p_soft"].isin([0.2, 0.4, 0.6, 0.8]).mean()
    print(f"\ntotal errors {len(err)}; in 2/5-3/5 bands: "
          f"{err['p_soft'].isin([0.4, 0.6]).sum()} ({contested_share:.1%})")
    print(f"errors on ANY-disagreement items (1-4 votes): "
          f"{err['p_soft'].isin([0.2, 0.4, 0.6, 0.8]).sum()} ({near_share:.1%})")

    fig, ax = plt.subplots(figsize=(3.3, 2.5), dpi=300)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    rng = np.random.RandomState(7)
    ax.axvspan(min(fold_ts), max(fold_ts), color=GRID, alpha=0.55, lw=0,
               zorder=0)
    ax.axvline(0.5, color=MUTED, ls="--", lw=0.8, zorder=1)

    for yi, b in enumerate(bands):
        s = d[d["p_soft"] == b]
        jitter = rng.uniform(-0.26, 0.26, len(s))
        colors = np.where(s["correct"] == 1, BLUE, ORANGE)
        ax.scatter(s["p_enth"], yi + jitter, s=2.2, c=colors, alpha=0.45,
                   lw=0, zorder=2)
        q1, med, q3 = s["p_enth"].quantile([.25, .5, .75])
        ax.plot([q1, q3], [yi - 0.36, yi - 0.36], color=INK, lw=1.0,
                solid_capstyle="butt", zorder=3)
        ax.plot([med, med], [yi - 0.44, yi - 0.28], color=INK, lw=1.3,
                zorder=4)

    for yi, b in zip((2, 3), (0.4, 0.6)):
        fc = d.loc[d["p_soft"] == b, "correct"].mean()
        ax.text(1.015, yi, f"{fc:.0%} “correct”", va="center", ha="left",
                fontsize=6, color=ORANGE, fontstyle="italic")
    for yi, b in zip((0, 1, 4, 5), (0.0, 0.2, 0.8, 1.0)):
        fc = d.loc[d["p_soft"] == b, "correct"].mean()
        ax.text(1.015, yi, f"{fc:.0%}", va="center", ha="left",
                fontsize=6, color=MUTED)

    ax.set_yticks(range(6))
    ax.set_yticklabels(labels)
    ax.set_ylabel("annotator votes for enthymeme", labelpad=2)
    ax.set_xlabel("model probability of enthymeme (out-of-fold)", labelpad=2)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.65, 5.65)
    ax.tick_params(length=2, pad=1.5)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)

    ax.scatter([], [], s=6, c=BLUE, label="counted correct")
    ax.scatter([], [], s=6, c=ORANGE, label="counted error")
    ax.legend(loc="upper left", bbox_to_anchor=(0.0, 1.02), frameon=False,
              fontsize=6, handletextpad=0.1, borderpad=0.1,
              labelspacing=0.2)

    fig.tight_layout(pad=0.3)
    for ext in ("pdf", "png"):
        fig.savefig(f"{OUT}/f1_blindspot.{ext}", bbox_inches="tight")
    print(f"\nsaved {OUT}/f1_blindspot.pdf/.png")


if __name__ == "__main__":
    main()
