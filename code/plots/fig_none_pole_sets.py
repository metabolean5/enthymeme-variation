"""
fig none_pole_sets.{pdf,png} (Final/figures/) — the none_pole strip plot
restricted to the UNION of the three none-side success sets (166 tweets):
top strip = text-only, bottom = betabin, SAME tweets in both. Same
region coloring (committed p<.2 blue / huddle p>=.35 orange / between
gray), KDE outlines, shares annotated.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import gaussian_kde

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"
OUT = f"{BASE}/results/repackaged"

INK = "#1a202c"; MUTED = "#718096"
BLUE = "#2b6cb0"; ORANGE = "#dd6b20"; GRAY = "#a0aec0"

plt.rcParams.update({
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Times", "Nimbus Roman",
                   "Liberation Serif", "DejaVu Serif"],
    "pdf.fonttype": 42, "ps.fonttype": 42,
    "font.size": 8, "axes.labelsize": 8, "xtick.labelsize": 7.5,
    "ytick.labelsize": 8, "axes.linewidth": 0.6,
    "text.color": INK, "axes.edgecolor": INK,
    "xtick.color": INK, "ytick.color": INK,
})
SETC = {"consistency": "#2b6cb0", "calibration": "#2f855a",
        "depth": "#dd6b20"}

sets = {f: set(pd.read_csv(f"{OUT}/success_set_{f}.csv",
               dtype={"id": str})["id"])
        for f in ["depth", "calibration", "consistency"]}
union = sets["depth"] | sets["calibration"] | sets["consistency"]
to = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                 dtype={"id": str})
bb = pd.read_csv(f"{BASE}/results/betabin_esl_soft/oof_predictions.csv",
                 dtype={"id": str})
hd = pd.read_csv(f"{BASE}/results/textonly_esl_hard/oof_predictions.csv",
                 dtype={"id": str})
gt = pd.read_csv(f"{BASE}/results/gated_v9_fz6_esl_soft/oof_predictions.csv",
                 dtype={"id": str})
sel_to = to[to["id"].isin(union)][["id", "p_enth"]].rename(
    columns={"p_enth": "p_to"}).merge(
    bb[["id", "p_enth"]].rename(columns={"p_enth": "p_bb"}), on="id").merge(
    hd[["id", "p_enth"]].rename(columns={"p_enth": "p_hd"}), on="id").merge(
    gt[["id", "p_enth"]].rename(columns={"p_enth": "p_gt"}), on="id")


def cat(i):  # priority: consistency > calibration > depth
    if i in sets["consistency"]:
        return "consistency"
    if i in sets["calibration"]:
        return "calibration"
    return "depth"


sel_to["cat"] = sel_to["id"].map(cat)
ps = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                 dtype={"id": str})[["id", "p_soft"]]
sel_to = sel_to.merge(ps, on="id")
p_to, p_bb = sel_to["p_to"].values, sel_to["p_bb"].values
p_hd = sel_to["p_hd"].values
p_gt = sel_to["p_gt"].values
p_gold = sel_to["p_soft"].values
cols = sel_to["cat"].map(SETC).values
n = len(sel_to)
print("category counts:", sel_to["cat"].value_counts().to_dict())

rng = np.random.RandomState(7)
fig, ax = plt.subplots(figsize=(3.4, 4.7), dpi=300)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.axvline(0.5, color=MUTED, ls="--", lw=0.8, zorder=1)

for name, p, y0 in [("text-only hard", p_hd, 4.0),
                    ("gated RST", p_gt, 3.0),
                    ("text-only soft", p_to, 2.0), ("betabin", p_bb, 1.0),
                    ("annotators (gold)", p_gold, 0.0)]:
    jit = rng.uniform(-0.16, 0.16, n)
    ax.scatter(p, y0 + jit, s=4.5, c=cols, alpha=0.7, lw=0, zorder=2)
    kde = gaussian_kde(p, bw_method=0.3)
    xs = np.linspace(0, 1, 300)
    dens = kde(xs); dens = dens / dens.max() * 0.30
    ax.plot(xs, y0 + 0.22 + dens, color=INK, lw=0.8, zorder=3)
    ax.text(0.985, y0 + 0.34, f"median $p$ = {np.median(p):.2f}",
            transform=ax.get_yaxis_transform(), ha="right",
            fontsize=6.5, color=MUTED)
    print(f"{name}: median {np.median(p):.3f}")

for lab, c in SETC.items():
    ax.scatter([], [], s=8, c=c, label=lab)
ax.legend(loc="upper left", frameon=False, fontsize=6.5,
          handletextpad=0.2, borderpad=0.2, labelspacing=0.3,
          title="set (priority-colored)", title_fontsize=6.5)

ax.set_yticks([0.05, 1.05, 2.05, 3.05, 4.05])
ax.set_yticklabels(["annotators\n(gold)", "betabin", "text-only\nsoft", "gated\nRST", "text-only\nhard"])
ax.set_xlabel("probability of enthymeme (models: out-of-fold; gold: vote fraction)", labelpad=2)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.35, 4.85)
ax.set_title(f"none-side success tweets, same items in all strips "
             f"(n = {n})", fontsize=8, loc="left", pad=3)
ax.tick_params(length=2, pad=1.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)

fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG}/none_pole_sets.{ext}", bbox_inches="tight")
print(f"saved {FIG}/none_pole_sets.pdf/.png")
