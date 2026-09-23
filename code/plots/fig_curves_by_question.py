"""
fig curves_by_question.{pdf,png} (Final/figures/) — learning curves for
EXACTLY the metrics of the soft-metrics paper table (tab:soft_metrics):
hard F1, ambiguity Spearman, Manhattan, soft cross-entropy, soft-ECE,
consensus separation, per-vote rho*. 7 panels + legend slot; mean line
with +/-1 sd ribbon over repeated stratified draws (4/3/3; single draw at
1,334). Systems: classical (TF-IDF+v9+tropes LogReg), gated v9, textonly
hard/soft, betabin. Reuses the run discovery + classical prob cache of
fig_metric_curves.py.
"""

import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import spearmanr
from sklearn.metrics import f1_score

_CODE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
for _d in [_CODE] + [os.path.join(_CODE, _s) for _s in
                     ("modeling", "metrics", "analysis", "plots")]:
    if _d not in sys.path:
        sys.path.insert(0, _d)
from fig_metric_curves import (BASE, COLORS, DRAWS, EPS, FIG, GRID, INK,
                               MUTED, OUT, SIZES, SYSTEMS, classical_probs,
                               dstar_for, vote_matrix)

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})


def table_metrics(d, votes):
    p, q, y = d["p_enth"].values, d["p_soft"].values, d["hard"].values
    ce = -(q * np.log(np.clip(p, EPS, 1)) +
           (1 - q) * np.log(np.clip(1 - p, EPS, 1)))
    H = -(q * np.log2(np.clip(q, EPS, 1)) +
          (1 - q) * np.log2(np.clip(1 - q, EPS, 1)))
    unc = 1 - np.abs(2 * p - 1)
    bins = np.clip((p * 10).astype(int), 0, 9)
    ece = sum((bins == b).mean() * abs(p[bins == b].mean()
                                      - q[bins == b].mean())
              for b in range(10) if (bins == b).sum())
    V = votes.loc[d["id"]].values
    S = np.abs(V - p[:, None])
    rho = spearmanr(S.ravel(), dstar_for(V).ravel()).statistic
    return {
        "hard macro-F1": f1_score(y, d["pred"].values, average="macro"),
        "ambiguity Spearman": spearmanr(unc, H).statistic,
        "Manhattan distance": np.abs(p - q).mean(),
        "soft cross-entropy": ce.mean(),
        "soft-ECE": ece,
        "consensus separation": p[q == 1].mean() - p[q == 0].mean(),
        r"per-vote $\rho^*$ (ours)": rho,
    }


def main():
    import os
    votes = vote_matrix()
    rows = []
    for size in SIZES:
        for dr in DRAWS[size]:
            rows.append({"system": "classical", "size": size,
                         **table_metrics(classical_probs(size, dr), votes)})
    for sysname, fn in SYSTEMS.items():
        for size in SIZES:
            for dr in DRAWS[size]:
                f = f"{BASE}/results/{fn(size, dr)}/oof_predictions.csv"
                if not os.path.exists(f):
                    continue
                rows.append({"system": sysname, "size": size,
                             **table_metrics(
                                 pd.read_csv(f, dtype={"id": str}), votes)})
    df = pd.DataFrame(rows)
    df.to_csv(f"{OUT}/curves_by_question.csv", index=False)

    PANELS = [
        ("ambiguity Spearman", "where", True),
        ("Manhattan distance", "depth", False),
        ("soft cross-entropy", "depth", False),
        ("soft-ECE", "calibration", False),
        ("consensus separation", "calibration", True),
        (r"per-vote $\rho^*$ (ours)", "consistency", True),
    ]
    fig, axes = plt.subplots(3, 2, figsize=(4.4, 5.8), dpi=300)
    fig.patch.set_facecolor("white")
    xpos = {300: 0, 600: 1, 900: 2, 1334: 3}
    letters = "abcdef"
    for k, (ax, (met, quest, up)) in enumerate(
            zip(axes.ravel()[:6], PANELS)):
        ax.set_facecolor("white")
        for sysname, color in COLORS.items():
            sub = df[df["system"] == sysname]
            xs, means, sds = [], [], []
            for size in SIZES:
                v = sub.loc[sub["size"] == size, met].values
                if not len(v):
                    continue
                xs.append(xpos[size])
                means.append(v.mean())
                sds.append(v.std(ddof=1) if len(v) > 1 else 0.0)
            xs, means, sds = map(np.array, (xs, means, sds))
            ax.fill_between(xs, means - sds, means + sds, color=color,
                            alpha=0.13, lw=0, zorder=2)
            ax.plot(xs, means, color=color, lw=1.2, marker="o", ms=2.4,
                    mec="white", mew=0.35, zorder=3, label=sysname)
        arrow = r"$\uparrow$" if up else r"$\downarrow$"
        ax.set_title(f"({letters[k]})  {met} {arrow}", pad=3, loc="left",
                     fontsize=9)
        ax.text(0.985, 0.975, quest, transform=ax.transAxes, ha="right",
                va="top", fontsize=8, color=MUTED, fontstyle="italic")
        ax.set_xticks(range(4))
        ax.set_xticklabels(["300", "600", "900", "1334"])
        ax.set_xlim(-0.3, 3.3)
        ax.tick_params(length=2, pad=1.5)
        ax.grid(axis="y", color=GRID, lw=0.4)
        ax.set_axisbelow(True)
        for sp in ("top", "right"):
            ax.spines[sp].set_visible(False)
        ax.spines["left"].set_color(MUTED)
        ax.spines["bottom"].set_color(MUTED)
        if k >= 4:
            ax.set_xlabel("training-pool size", labelpad=2, fontsize=8.5)
    handles, labels = axes[0, 0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", frameon=False,
               ncol=5, fontsize=8, handletextpad=0.35, columnspacing=0.9,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(pad=0.3, h_pad=0.9, w_pad=0.9, rect=(0, 0.045, 1, 1))
    for ext in ("pdf", "png"):
        fig.savefig(f"{FIG}/curves_by_question.{ext}", bbox_inches="tight")
    print(f"saved {FIG}/curves_by_question.pdf/.png")
    print(df.groupby(["system", "size"]).mean().round(3).to_string())


if __name__ == "__main__":
    main()
