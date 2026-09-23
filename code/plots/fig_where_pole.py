"""
fig where_pole.{pdf,png} (Final/figures/) — the WHERE success set (15
contested tweets, 11x 2/5 + 4x 3/5) under both models, same strip layout
as none_pole_sets: top = text-only, bottom = betabin, SAME tweets.
Points colored by vote band (2/5 vs 3/5). For contested items the ideal
probability IS ~0.5 (shaded target zone .35-.65): here betabin succeeds
by STAYING at the coin flip while the baseline drifts confident.
"""

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

BASE = os.environ.get("ENTH_ROOT", os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
FIG = f"{BASE}/figures"
OUT = f"{BASE}/results/repackaged"

INK = "#1a202c"; MUTED = "#718096"; SHADE = "#edf2f7"
C2 = "#2b6cb0"   # 2/5
C3 = "#dd6b20"   # 3/5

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

sel = pd.read_csv(f"{OUT}/success_set_where.csv", dtype={"id": str})
to = pd.read_csv(f"{BASE}/results/textonly_esl_soft/oof_predictions.csv",
                 dtype={"id": str})
bb = pd.read_csv(f"{BASE}/results/betabin_esl_soft/oof_predictions.csv",
                 dtype={"id": str})
m = sel[["id", "p_soft"]].merge(
    to[["id", "p_enth"]].rename(columns={"p_enth": "p_to"}), on="id").merge(
    bb[["id", "p_enth"]].rename(columns={"p_enth": "p_bb"}), on="id")
n = len(m)
cols = np.where(m["p_soft"] == 0.4, C2, C3)

rng = np.random.RandomState(7)
fig, ax = plt.subplots(figsize=(3.4, 2.2), dpi=300)
fig.patch.set_facecolor("white"); ax.set_facecolor("white")
ax.axvspan(0.35, 0.65, color=SHADE, lw=0, zorder=0)
ax.text(0.5, 1.72, "target zone for a 2--3 split", ha="center",
        fontsize=6.5, color=MUTED, fontstyle="italic")
ax.axvline(0.5, color=MUTED, ls="--", lw=0.8, zorder=1)

for name, col, y0 in [("text-only", "p_to", 1.0), ("betabin", "p_bb", 0.0)]:
    p = m[col].values
    jit = rng.uniform(-0.13, 0.13, n)
    ax.scatter(p, y0 + jit, s=16, c=cols, alpha=0.85, lw=0.4,
               edgecolors="white", zorder=3)
    for pi, yi in zip(p, y0 + jit):
        pass
    med = np.median(p)
    ax.plot([med, med], [y0 - 0.22, y0 + 0.22], color=INK, lw=1.2,
            zorder=4)
    ax.text(0.985, y0 + 0.30, f"median $p$ = {med:.2f}",
            transform=ax.get_yaxis_transform(), ha="right",
            fontsize=6.5, color=MUTED)
    print(f"{name}: median {med:.3f}, in target zone "
          f"{((p>=.35)&(p<.65)).mean():.0%}")

# connect the same tweet across strips with faint lines
for _, r in m.iterrows():
    ax.plot([r["p_to"], r["p_bb"]], [0.80, 0.22], color=MUTED, lw=0.4,
            alpha=0.35, zorder=1)

ax.scatter([], [], s=16, c=C2, label="2/5 votes (n=11)")
ax.scatter([], [], s=16, c=C3, label="3/5 votes (n=4)")
ax.legend(loc="upper left", frameon=False, fontsize=6.5,
          handletextpad=0.2, borderpad=0.2, labelspacing=0.3)

ax.set_yticks([0.0, 1.0])
ax.set_yticklabels(["betabin", "text-only"])
ax.set_xlabel("model probability of enthymeme (out-of-fold)", labelpad=2)
ax.set_xlim(-0.02, 1.02); ax.set_ylim(-0.35, 1.85)
ax.set_title("where-set tweets: contested items, same in both strips "
             f"(n = {n})", fontsize=8, loc="left", pad=3)
ax.tick_params(length=2, pad=1.5)
for sp in ("top", "right"):
    ax.spines[sp].set_visible(False)
ax.spines["left"].set_color(MUTED); ax.spines["bottom"].set_color(MUTED)

fig.tight_layout(pad=0.3)
for ext in ("pdf", "png"):
    fig.savefig(f"{FIG}/where_pole.{ext}", bbox_inches="tight")
print(f"saved {FIG}/where_pole.pdf/.png")
